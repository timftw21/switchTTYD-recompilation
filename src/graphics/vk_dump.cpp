// run --dump-targets (vk_dump.h).

#include "graphics/vk_dump.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <mutex>
#include <thread>

#include "graphics/nvn.h"
#include "graphics/nvn_internal.h"
#include "graphics/vk_draw.h"
#include "graphics/texel.h"
#include "graphics/vk_png.h"
#include "graphics/vk_resources.h"

namespace ttyd {

namespace {

struct Entry {
    u32 seq = 0;
    std::string what;
    u32 texture_id = 0, nvn_format = 0;
    std::string vk_format;
    u32 width = 0, height = 0, level = 0, layer = 0, layer_count = 1, levels = 1, depth = 1;
    u64 draws_before = 0;
    std::vector<std::string> notes;  // the draws and dispatches since the previous dump (JSON text each)
    std::string png;
    std::string problem;             // why nothing was decoded
    u32 channels = 0;
    double min[4] = {}, max[4] = {}, mean[4] = {};
    bool has_pixel = false;
    float pixel[4] = {};  // the values at --dump-pixel
    u64 pixels = 0, nan = 0, inf = 0, above_one = 0, below_zero = 0;
    bool is_float = false;
};

std::mutex g_lock;
u32 g_present = 0;
fs::path g_dir;
std::atomic<u64> g_last_frame{0};
u32 g_seq = 0;
u64 g_draw_base = ~u64{0};
std::vector<Entry> g_entries;
std::vector<std::string> g_pending;
std::vector<NvnTexture*> g_sampled;
struct BufferDump {
    std::string label;
    std::vector<std::string> words;
};
std::vector<BufferDump> g_buffers;
std::atomic<u64> g_in_flight{0};
std::atomic<u64> g_bytes_total{0};
constexpr u64 kInFlightLimit = 512ull << 20;

using texel::Desc;
using texel::Kind;
using texel::bc_format;
using texel::decode;
using texel::decode_bc;
using texel::describe;
using texel::preview_byte;

std::string safe_name(const std::string& text) {
    std::string out;
    for (const char c : text) out += (std::isalnum(static_cast<unsigned char>(c)) ? c : '-');
    return out;
}

void write_entry(Entry& e, Desc d, VkFormat f, const u8* data, bool flip, u32 block_bytes) {
    const u64 pixels = u64{e.width} * e.height;
    std::vector<float> values;
    if (block_bytes) {
        decode_bc(f, block_bytes, data, e.width, e.height, values, d.channels);
        d.kind = Kind::Unorm;
    } else {
        decode(f, d, data, pixels, values);
    }
    const u32 ch = e.channels = std::max(d.channels, 1u);
    if (const NvnOptions& o = nvn_options(); o.dump_pixel_x != ~0u && o.dump_pixel_x < e.width && o.dump_pixel_y < e.height) {
        e.has_pixel = true;
        for (u32 c = 0; c < 4; ++c) e.pixel[c] = values[(u64{o.dump_pixel_y} * e.width + o.dump_pixel_x) * 4 + c];
    }
    e.pixels = pixels;
    e.is_float = d.kind == Kind::Float;
    double sum[4] = {};
    double lo[4], hi[4];
    for (u32 c = 0; c < 4; ++c) {
        lo[c] = std::numeric_limits<double>::infinity();
        hi[c] = -std::numeric_limits<double>::infinity();
    }
    u64 counted[4] = {};
    for (u64 p = 0; p < pixels; ++p) {
        bool above = false, below = false;
        for (u32 c = 0; c < ch; ++c) {
            const float v = values[p * 4 + c];
            if (std::isnan(v)) {
                ++e.nan;
                continue;
            }
            if (std::isinf(v)) {
                ++e.inf;
                continue;
            }
            lo[c] = std::min<double>(lo[c], v);
            hi[c] = std::max<double>(hi[c], v);
            sum[c] += v;
            ++counted[c];
            above |= v > 1.0f;
            below |= v < 0.0f;
        }
        e.above_one += above;
        e.below_zero += below;
    }
    for (u32 c = 0; c < ch; ++c) {
        e.min[c] = counted[c] ? lo[c] : 0;
        e.max[c] = counted[c] ? hi[c] : 0;
        e.mean[c] = counted[c] ? sum[c] / static_cast<double>(counted[c]) : 0;
    }
    std::vector<u8> rgb(pixels * 3);
    const bool as_float = texel::preview_as_float(f, d);
    for (u32 y = 0; y < e.height; ++y)
        for (u32 x = 0; x < e.width; ++x) {
            const u64 from = u64{flip ? e.height - 1 - y : y} * e.width + x, to = u64{y} * e.width + x;
            for (u32 c = 0; c < 3; ++c) {
                const u32 source = ch == 1 ? 0 : (c < ch ? c : ch);  // one channel is grey; a missing channel is black
                const float v = source < ch ? values[from * 4 + source] : 0.0f;
                rgb[3 * to + c] = preview_byte(v, d.kind, as_float);
            }
            if (ch >= 1) {
                const float nanv = values[from * 4];
                if (std::isnan(nanv) || (ch > 1 && std::isnan(values[from * 4 + 1])) || (ch > 2 && std::isnan(values[from * 4 + 2]))) {
                    rgb[3 * to] = 255;
                    rgb[3 * to + 1] = 0;
                    rgb[3 * to + 2] = 255;
                }
            }
        }
    const fs::path path = g_dir / std::format("p{:04}-{:03}-{}-t{}-f{}.png", g_present, e.seq, safe_name(e.what), e.texture_id, e.nvn_format);
    if (vk_png_write(path, e.width, e.height, rgb)) e.png = display(path);
    else e.problem = "the PNG could not be written";
}

}  // namespace

// The draws executed since the first dump of the run (the caller holds g_lock).
static u64 vk_dump_draw_ordinal_locked() {
    const u64 draws = vk_counter(kVcDraws);
    if (g_draw_base == ~u64{0}) g_draw_base = draws;
    return draws - g_draw_base;
}

u64 vk_dump_draw_ordinal() {
    std::lock_guard lock(g_lock);
    return vk_dump_draw_ordinal_locked();
}

void vk_dump_start(u32 present, const fs::path& directory) {
    std::error_code ignored;
    fs::remove_all(directory, ignored);
    fs::create_directories(directory, ignored);
    std::lock_guard lock(g_lock);
    g_present = present;
    g_dir = directory;
}

bool vk_dump_recording() { return g_present != 0 && g_last_frame.load(std::memory_order_relaxed) + 1 == g_present; }

void vk_dump_note_present(u64 frame) { g_last_frame.store(frame, std::memory_order_relaxed); }

void vk_dump_note_draw(const std::string& json_text) {
    std::lock_guard lock(g_lock);
    if (g_pending.size() < 4096) g_pending.push_back(json_text);
}

void vk_dump_note_sampled(NvnTexture& texture) {
    std::lock_guard lock(g_lock);
    if (std::find(g_sampled.begin(), g_sampled.end(), &texture) == g_sampled.end()) g_sampled.push_back(&texture);
}

void vk_dump_sampled_flush(VkQueueData& q) {
    if (!vk_dump_recording()) return;
    std::vector<NvnTexture*> list;
    {
        std::lock_guard lock(g_lock);
        list.swap(g_sampled);
    }
    vk_end_rendering(q);
    for (NvnTexture* texture : list) {
        VkImageRec& img = vk_texture_image(*texture);
        const u32 layers = img.type == VK_IMAGE_TYPE_3D ? 1 : std::min(img.layers, 6u);
        for (u32 layer = 0; layer < layers; ++layer) vk_dump_image(q, *texture, VkViewInfo{}, "sampled", 0, layer);
        // the levels in between (the first two below the base and the last): a wrong layout of the smaller levels shows only there (M4g: the file select's card shadows)
        static const char* const kLevelNames[] = {"sampled", "sampled-level-1", "sampled-level-2"};
        for (u32 level = 1; level < std::min(img.levels, 3u) && img.levels > 3; ++level)
            for (u32 layer = 0; layer < layers; ++layer) vk_dump_image(q, *texture, VkViewInfo{}, kLevelNames[level], level, layer);
        if (img.levels > 1)
            for (u32 layer = 0; layer < layers; ++layer) vk_dump_image(q, *texture, VkViewInfo{}, "sampled-last-level", img.levels - 1, layer);
        vk_dump_throttle(q);
    }
    vk_queue_flush(q);  // the copies leave now: nothing else will submit this command buffer before the run ends
}

void vk_dump_image(VkQueueData& q, NvnTexture& texture, const VkViewInfo& view, const char* what, u32 level, u32 layer) {
    if (!vk_dump_recording()) return;
    VkImageRec& img = vk_texture_image(texture);
    Desc desc;
    Entry entry;
    {
        std::lock_guard lock(g_lock);
        entry.seq = ++g_seq;
        entry.notes = std::move(g_pending);
        g_pending.clear();
        entry.draws_before = vk_dump_draw_ordinal_locked();
    }
    entry.what = what;
    entry.texture_id = texture.id;
    entry.nvn_format = view.format ? view.format : texture.format;
    entry.levels = img.levels;
    entry.layer_count = img.layers;
    entry.depth = img.depth;
    entry.level = std::min(level != ~0u ? level : view.base_level, img.levels - 1);
    entry.layer = img.type == VK_IMAGE_TYPE_3D ? 0 : std::min(layer != ~0u ? layer : view.base_layer, img.layers - 1);
    entry.width = std::max(img.width >> entry.level, 1u);
    entry.height = std::max(img.height >> entry.level, 1u);
    entry.vk_format = std::format("{}", static_cast<u32>(img.format));
    const bool blocks = img.info.compressed && !img.info.astc;  // (an ASTC texture's image holds its decoded texels)
    const u32 block_bytes = blocks && bc_format(img.format) ? img.info.bytes : 0;
    if ((blocks && !block_bytes) || (!blocks && !describe(img.format, desc))) {
        entry.problem = std::format("the Vulkan format {} is not decoded by the dump", static_cast<u32>(img.format));
        std::lock_guard lock(g_lock);
        g_entries.push_back(std::move(entry));
        return;
    }
    const VkImageAspectFlags aspect = img.info.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : (img.info.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT);
    if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) desc.bytes = 1;
    const u64 bytes = block_bytes ? u64{(entry.width + 3) / 4} * ((entry.height + 3) / 4) * block_bytes : u64{entry.width} * entry.height * desc.bytes;
    VkCommandBuffer cb = vk_queue_cb(q);
    gpu_use_note(img.use, q, q.open_value);
    VkOwnedBuffer readback = vk_create_buffer(bytes, VkBufferKind::Readback);
    VkBufferImageCopy2 copy{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
    copy.imageSubresource = {aspect, entry.level, entry.layer, 1};
    copy.imageExtent = {entry.width, entry.height, 1};
    VkCopyImageToBufferInfo2 info{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2};
    info.srcImage = img.image;
    info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    info.dstBuffer = readback.buffer;
    info.regionCount = 1;
    info.pRegions = &copy;
    vk_barrier_all(cb);
    vkCmdCopyImageToBuffer2(cb, &info);
    VkMemoryBarrier2 host{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    host.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    host.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &host;
    vkCmdPipelineBarrier2(cb, &dep);
    g_in_flight.fetch_add(bytes);
    g_bytes_total.fetch_add(bytes);
    const bool flip = vk_origin_lower_left();
    const VkFormat format = img.format;
    vk_queue_after(q, q.open_value, [readback, entry, desc, format, flip, bytes, block_bytes]() mutable {
        vmaInvalidateAllocation(vk().vma, readback.allocation, 0, VK_WHOLE_SIZE);
        write_entry(entry, desc, format, static_cast<const u8*>(readback.mapped), flip, block_bytes);
        vk_destroy_buffer(readback);
        {
            std::lock_guard lock(g_lock);
            g_entries.push_back(std::move(entry));
        }
        g_in_flight.fetch_sub(bytes);
    });
}

void vk_dump_buffer(VkQueueData& q, VkBuffer buffer, u64 offset, u64 bytes, const std::string& label) {
    if (!vk_dump_recording()) return;
    bytes = std::min<u64>(bytes, 1024) & ~u64{3};
    if (bytes == 0) return;
    VkCommandBuffer cb = vk_queue_cb(q);
    VkOwnedBuffer readback = vk_create_buffer(bytes, VkBufferKind::Readback);
    vk_barrier_all(cb);
    const VkBufferCopy region{offset, 0, bytes};
    vkCmdCopyBuffer(cb, buffer, readback.buffer, 1, &region);
    VkMemoryBarrier2 host{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    host.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    host.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &host;
    vkCmdPipelineBarrier2(cb, &dep);
    g_in_flight.fetch_add(bytes);
    vk_queue_after(q, q.open_value, [readback, label, bytes]() mutable {
        vmaInvalidateAllocation(vk().vma, readback.allocation, 0, VK_WHOLE_SIZE);
        BufferDump dump;
        dump.label = label;
        const u32* words = static_cast<const u32*>(readback.mapped);
        for (u64 i = 0; i < bytes / 4; ++i) {
            const float f = std::bit_cast<float>(words[i]);
            dump.words.push_back(std::isfinite(f) && std::fabs(f) > 1e-30f && std::fabs(f) < 1e30f ? std::format("{:08x}={:.6g}", words[i], f) : std::format("{:08x}", words[i]));
        }
        vk_destroy_buffer(readback);
        {
            std::lock_guard lock(g_lock);
            g_buffers.push_back(std::move(dump));
        }
        g_in_flight.fetch_sub(bytes);
    });
}

void vk_dump_throttle(VkQueueData& q) {
    if (g_in_flight.load() < kInFlightLimit) return;
    vk_end_rendering(q);
    vk_queue_flush(q);
    const auto start = std::chrono::steady_clock::now();
    while (g_in_flight.load() > kInFlightLimit / 4 && std::chrono::steady_clock::now() - start < std::chrono::seconds(120)) std::this_thread::sleep_for(std::chrono::milliseconds(2));
}

void vk_dump_finish() {
    if (g_present == 0) return;
    const auto start = std::chrono::steady_clock::now();  // the writer may be behind the drain's own limit: every copy that was recorded gets its entry
    while (g_in_flight.load() > 0 && std::chrono::steady_clock::now() - start < std::chrono::seconds(180)) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    std::vector<Entry> entries;
    {
        std::lock_guard lock(g_lock);
        entries = g_entries;
    }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.seq < b.seq; });
    JsonWriter json;
    json.begin_object().field("present", g_present).field("images", static_cast<u64>(entries.size()));
    json.field("preview", "float formats: v / (1 + v), negative 0, NaN magenta; 8 and 10 bit normalized and sRGB: the stored values; depth: the stored value; integers: value / 255. Flipped vertically for the lower-left window origin.");
    json.key("targets").begin_array();
    for (const Entry& e : entries) {
        json.begin_object().field("seq", e.seq).field("what", e.what).field("texture", e.texture_id).field("nvn_format", e.nvn_format).field("vk_format", e.vk_format);
        json.field("width", e.width).field("height", e.height).field("level", e.level).field("layer", e.layer).field("texture_levels", e.levels).field("texture_layers", e.layer_count).field("texture_depth", e.depth);
        json.field("draws_before_this_in_the_present", e.draws_before);
        if (!e.png.empty()) json.field("png", e.png);
        if (!e.problem.empty()) json.field("problem", e.problem);
        if (e.channels) {
            json.key("channels").begin_array();
            for (u32 c = 0; c < e.channels; ++c) json.begin_object().field("min", e.min[c]).field("max", e.max[c]).field("mean", e.mean[c]).end_object();
            json.end_array();
            if (e.has_pixel) {
                json.key("pixel_at_dump_pixel").begin_array();
                for (u32 c = 0; c < e.channels; ++c) json.value(static_cast<double>(e.pixel[c]));
                json.end_array();
            }
            json.field("pixels", e.pixels).field("nan", e.nan).field("inf", e.inf).field("pixels_with_a_channel_above_1", e.above_one).field("pixels_with_a_channel_below_0", e.below_zero);
        }
        json.key("draws_and_dispatches_since_the_previous_dump").begin_array();
        for (const std::string& note : e.notes) json.value(note);
        json.end_array();
        json.end_object();
    }
    json.end_array();
    json.key("buffers").begin_array();
    {
        std::lock_guard lock(g_lock);
        for (const BufferDump& b : g_buffers) {
            json.begin_object().field("label", b.label).key("words").begin_array();
            for (const std::string& w : b.words) json.value(w);
            json.end_array().end_object();
        }
    }
    json.end_array().end_object();
    try {
        write_text(g_dir / "targets.json", json.text());
    } catch (const std::exception&) {
    }
}

void vk_dump_report(JsonWriter& json) {
    if (g_present == 0) return;
    std::lock_guard lock(g_lock);
    json.key("dump_targets").begin_object().field("present", g_present).field("images", static_cast<u64>(g_entries.size())).field("readback_bytes", g_bytes_total.load()).field("directory", display(g_dir)).end_object();
}

}  // namespace ttyd
