// The texture survey (vk_survey.h).

#include "graphics/vk_survey.h"

#include <algorithm>
#include <array>
#include <format>
#include <map>
#include <mutex>
#include <set>

#include "graphics/vk_queue.h"
#include "graphics/vk_shaders.h"
#include "graphics/vk_state.h"

namespace ttyd {

bool g_vk_survey_on = false;

namespace {

constexpr u32 kUseCount = static_cast<u32>(SurveyUse::Count);

// A possible GPU write is distinct from a measured change. A buffer-to-texture copy is both an upload and a GPU write.
bool gpu_write(SurveyUse use) {
    switch (use) {
        case SurveyUse::ColorTarget: case SurveyUse::DepthTarget: case SurveyUse::ClearColor: case SurveyUse::ClearDepth: case SurveyUse::ClearTexture:
        case SurveyUse::DispatchImage: case SurveyUse::DrawImage: case SurveyUse::BufferToTexture: case SurveyUse::CopyDest: return true;
        default: return false;
    }
}
bool upload(SurveyUse use) { return use == SurveyUse::BufferToTexture || use == SurveyUse::MemoryUpload || use == SurveyUse::CpuWriteTexels; }

struct Counts {
    u64 n[kUseCount] = {};
    u64 upload_after_gpu_write = 0;  // uploads (buffer copies, memory uploads, CPU texel writes) into the texture after the GPU had written it
    bool any() const {
        for (const u64 v : n)
            if (v) return true;
        return false;
    }
};

struct TexRec {
    u32 id = 0, target = 0, format = 0, flags = 0, samples = 0, width = 0, height = 0, depth = 0, levels = 0, stride = 0, pool = 0;
    bool cpu_visible = false, virtual_pool = false;
    u64 offset = 0, size = 0;
    u32 vk_format = 0, vk_usage = 0, image_levels = 0, image_layers = 0;
    std::vector<u32> image_users;  // the textures that share the VkImage (same pool, offset and shape), at the last use
    SurveyUse first_use = SurveyUse::Count;
    u64 first_present = 0, first_ordinal = 0;
    bool gpu_written = false;
    u64 first_write_present = 0;
    Counts total;
    std::vector<Counts> windows;
};

struct SigTarget {
    u32 id = 0, level = 0, layer = 0, layers = 1;
};
struct SigBinding {
    u32 stage = 0, slot = 0, descriptor = 0, texture = 0, base_level = 0, level_count = 0, base_layer = 0, layer_count = 0;
    bool image = false;
};
struct Signature {
    bool dispatch = false;
    u32 groups[3] = {};
    std::vector<SurveyStage> stages;
    std::vector<SigTarget> colors;
    SigTarget depth;
    bool has_depth = false;
    std::vector<SigBinding> bindings;
    SurveyCommand state;  // the state fields only (its pointers are not kept: bindings is empty)
    u64 count = 0, first_present = 0, first_ordinal = 0;
};

struct Event {
    std::string kind, textures, detail;
    u64 count = 0, first_present = 0;
};

struct Window {
    u32 from = 0, to = 0;
    u64 presents = 0;
    std::map<std::string, Signature> commands;
    std::map<std::string, Event> events;
    u64 commands_dropped = 0, events_dropped = 0;
};

constexpr size_t kMostSignatures = 40000, kMostEvents = 40000;

std::mutex g_lock;
std::vector<Window> g_windows;
std::map<u32, TexRec> g_textures;
fs::path g_file;
u64 g_last_present = 0;   // the last present seen: the work being recorded is the next one's
u64 g_ordinal = 0;
u64 g_written_bytes = 0, g_commands_total = 0;
std::map<u32, u64> g_window_textures;  // the window textures presented, by id: how often
std::map<std::array<u32, 4>, u64> g_window_crops;  // the crops the window had at a present: how often

// The window the work being recorded belongs to, or -1.
int current_window() {
    const u64 frame = g_last_present + 1;
    for (size_t i = 0; i < g_windows.size(); ++i)
        if (frame >= g_windows[i].from && frame <= g_windows[i].to) return static_cast<int>(i);
    return -1;
}

TexRec& rec_of(const NvnTexture& t) {
    TexRec& r = g_textures[t.id];
    if (r.id == 0) {
        r.id = t.id;
        r.target = t.target;
        r.format = t.format;
        r.flags = t.flags;
        r.samples = t.samples;
        r.width = t.width;
        r.height = t.height;
        r.depth = t.depth;
        r.levels = t.levels;
        r.stride = t.stride;
        r.offset = t.offset;
        r.size = t.size;
        if (t.pool) {
            r.pool = t.pool->id;
            r.cpu_visible = t.pool->cpu_visible;
            r.virtual_pool = t.pool->virtual_pool;
        }
        r.windows.assign(g_windows.size(), Counts{});
    }
    // the image's facts, once it exists (it is made when a command first uses the texture, so a use is the time to look)
    if (t.vk && t.vk->image) {
        const VkImageRec& img = *t.vk->image;
        r.vk_format = static_cast<u32>(img.format);
        r.vk_usage = static_cast<u32>(img.usage);
        r.image_levels = img.levels;
        r.image_layers = img.layers;
        if (img.users.size() != r.image_users.size()) {
            r.image_users.clear();
            for (const NvnTexture* user : img.users) r.image_users.push_back(user->id);
            std::sort(r.image_users.begin(), r.image_users.end());
        }
    }
    return r;
}

void count_use(const NvnTexture& t, SurveyUse use, bool can_write = true) {
    TexRec& r = rec_of(t);
    const int w = current_window();
    ++g_ordinal;
    if (r.first_use == SurveyUse::Count) {
        r.first_use = use;
        r.first_present = g_last_present + 1;
        r.first_ordinal = g_ordinal;
    }
    ++r.total.n[static_cast<u32>(use)];
    if (w >= 0) ++r.windows[static_cast<size_t>(w)].n[static_cast<u32>(use)];
    if (upload(use) && r.gpu_written) {
        ++r.total.upload_after_gpu_write;
        if (w >= 0) ++r.windows[static_cast<size_t>(w)].upload_after_gpu_write;
    }
    if (can_write && gpu_write(use) && !r.gpu_written) {
        r.gpu_written = true;
        r.first_write_present = g_last_present + 1;
    }
}

void add_event(const std::string& kind, const std::string& textures, const std::string& detail) {
    const int w = current_window();
    if (w < 0) return;
    Window& win = g_windows[static_cast<size_t>(w)];
    const std::string key = kind + "|" + textures + "|" + detail;
    auto it = win.events.find(key);
    if (it == win.events.end()) {
        if (win.events.size() >= kMostEvents) {
            ++win.events_dropped;
            return;
        }
        it = win.events.emplace(key, Event{kind, textures, detail, 0, g_last_present + 1}).first;
    }
    ++it->second.count;
}

}  // namespace

const char* survey_use_name(SurveyUse use) {
    static const char* const names[kUseCount] = {"color_target", "depth_target", "clear_color", "clear_depth", "clear_texture", "dispatch_image", "draw_image", "sampled_draw", "sampled_dispatch",
                                                 "copy_source", "copy_dest", "buffer_to_texture", "texture_to_buffer", "cpu_read_texels", "cpu_write_texels", "memory_upload", "present_source"};
    return names[static_cast<u32>(use)];
}

void vk_survey_start(const std::vector<std::pair<u32, u32>>& windows, const fs::path& file) {
    std::lock_guard lock(g_lock);
    g_windows.clear();
    for (const auto& [from, to] : windows) {
        Window w;
        w.from = from;
        w.to = to;
        g_windows.push_back(std::move(w));
    }
    g_file = file;
    g_vk_survey_on = true;
}

void vk_survey_note_present(u64 frame, NvnTexture* window_texture, const u32 crop[4]) {
    std::lock_guard lock(g_lock);
    const int w = current_window();  // the frame just presented is the one these commands belonged to
    if (w >= 0) ++g_windows[static_cast<size_t>(w)].presents;
    if (window_texture) {
        count_use(*window_texture, SurveyUse::PresentSource);
        ++g_window_textures[window_texture->id];
        ++g_window_crops[{crop[0], crop[1], crop[2], crop[3]}];
    }
    g_last_present = frame;
}

void vk_survey_use(const NvnTexture& texture, SurveyUse use, const std::string& detail) {
    std::lock_guard lock(g_lock);
    count_use(texture, use);
    // the uses that carry a region or a view are events of their own (the clears, copies, readbacks and uploads), listed by what they touched
    if (use != SurveyUse::PresentSource) add_event(survey_use_name(use), std::format("{}", texture.id), detail);
}

void vk_survey_copy(const NvnTexture& source, const NvnTexture& dest, const std::string& detail) {
    std::lock_guard lock(g_lock);
    count_use(source, SurveyUse::CopySource);
    count_use(dest, SurveyUse::CopyDest);
    add_event("copy_texture_to_texture", std::format("{}>{}", source.id, dest.id), detail);
}

void vk_survey_clear(const NvnTexture& texture, SurveyUse use, const VkViewInfo& view, s32 x, s32 y, u32 width, u32 height, u32 mask) {
    std::lock_guard lock(g_lock);
    count_use(texture, use, width && height && mask);
    add_event(survey_use_name(use), std::format("{}", texture.id), std::format("level {} layers {}+{} rect {},{} {}x{} mask 0x{:x}", view.base_level, view.base_layer, std::max(view.layer_count, 1u), x, y, width, height, mask));
}

void vk_survey_command(VkQueueData& queue, const SurveyCommand& cmd) {
    std::lock_guard lock(g_lock);
    const RecordState& r = *queue.record;
    Signature sig;
    sig.dispatch = cmd.dispatch;
    std::copy(std::begin(cmd.groups), std::end(cmd.groups), std::begin(sig.groups));
    sig.stages = cmd.stages;
    std::set<std::pair<u32, u32>> counted;  // (texture, use): a texture bound at two slots counts once for the command
    auto once = [&](const NvnTexture& t, SurveyUse use, bool can_write = true) {
        if (counted.insert({t.id, static_cast<u32>(use)}).second) count_use(t, use, can_write);
    };
    if (!cmd.dispatch) {
        for (u32 i = 0; i < r.colors.size(); ++i) {
            const Target& t = r.colors[i];
            if (!t.texture) continue;
            sig.colors.push_back({t.texture->id, t.view.base_level, t.view.base_layer, std::max(t.view.layer_count, 1u)});
            once(*t.texture, SurveyUse::ColorTarget, r.draw.writes_color(i));
        }
        if (r.depth.texture) {
            sig.has_depth = true;
            sig.depth = {r.depth.texture->id, r.depth.view.base_level, r.depth.view.base_layer, std::max(r.depth.view.layer_count, 1u)};
            const auto& info = vk_texture_image(*r.depth.texture).info;
            once(*r.depth.texture, SurveyUse::DepthTarget, (info.depth && r.draw.writes_depth()) || (info.stencil && r.draw.writes_stencil()));
        }
    }
    for (const SurveyBinding& b : cmd.bindings) {
        if (!b.texture) continue;
        sig.bindings.push_back({static_cast<u32>(b.stage), b.slot, b.descriptor, b.texture->id, b.view.base_level, b.view.level_count, b.view.base_layer, b.view.layer_count, b.image});
        once(*b.texture, b.image ? (cmd.dispatch ? SurveyUse::DispatchImage : SurveyUse::DrawImage) : (cmd.dispatch ? SurveyUse::SampledDispatch : SurveyUse::SampledDraw));
    }
    ++g_commands_total;
    const int w = current_window();
    if (w < 0) return;
    sig.state = cmd;
    sig.state.bindings.clear();
    sig.state.stages.clear();
    // the signature's key: everything that is in the output but the count
    std::string key = cmd.dispatch ? std::format("D{},{},{}", cmd.groups[0], cmd.groups[1], cmd.groups[2]) : "G";
    for (const SurveyStage& s : cmd.stages) key += std::format("|{}:{}:{}{}", static_cast<u32>(s.kind), s.hash.substr(0, 12), s.bindless ? "b" : "", s.c2_indirect ? "i" : "");
    for (const SigTarget& t : sig.colors) key += std::format("|c{}.{}.{}.{}", t.id, t.level, t.layer, t.layers);
    if (sig.has_depth) key += std::format("|z{}.{}.{}.{}", sig.depth.id, sig.depth.level, sig.depth.layer, sig.depth.layers);
    for (const SigBinding& b : sig.bindings) key += std::format("|t{}.{}.{}.{}.{}.{}.{}.{}.{}", b.stage, b.slot, b.image ? 'i' : 't', b.descriptor, b.texture, b.base_level, b.level_count, b.base_layer, b.layer_count);
    if (!cmd.dispatch) key += std::format("|bases{},{}|writes{:x},{},{}", cmd.base_vertex, cmd.base_instance, cmd.channel_mask, cmd.writes_depth, cmd.writes_stencil);
    key += std::format("|m{}|n{}x{}|i{}|v{:g},{:g},{:g},{:g}/{}|d{:g},{:g}|s{},{},{},{}/{}|vc{}|lw{:g}|ps{:g}|po{:g},{:g},{:g}|pw{:x}|ds{:x}|ms{}|be{:x}|pr{}", cmd.mode, cmd.count, cmd.instances, cmd.indexed, cmd.viewport[0], cmd.viewport[1], cmd.viewport[2],
                       cmd.viewport[3], cmd.viewport_set, cmd.depth_range[0], cmd.depth_range[1], cmd.scissor[0], cmd.scissor[1], cmd.scissor[2], cmd.scissor[3], cmd.scissor_set, cmd.viewport_count, cmd.line_width,
                       cmd.point_size, cmd.polygon_offset_factor, cmd.polygon_offset_units, cmd.polygon_offset_clamp, cmd.polygon_word, cmd.depth_stencil0, cmd.multisample_set, cmd.blend_enables, cmd.primitive_restart);
    Window& win = g_windows[static_cast<size_t>(w)];
    auto it = win.commands.find(key);
    if (it == win.commands.end()) {
        if (win.commands.size() >= kMostSignatures) {
            ++win.commands_dropped;
            return;
        }
        sig.first_present = g_last_present + 1;
        sig.first_ordinal = g_ordinal;
        it = win.commands.emplace(key, std::move(sig)).first;
    }
    ++it->second.count;
}

namespace {

std::string hex(u64 v) { return std::format("0x{:x}", v); }

void write_counts(JsonWriter& json, const Counts& c) {
    json.begin_object();
    for (u32 i = 0; i < kUseCount; ++i)
        if (c.n[i]) json.field(survey_use_name(static_cast<SurveyUse>(i)), c.n[i]);
    if (c.upload_after_gpu_write) json.field("upload_after_gpu_write", c.upload_after_gpu_write);
    json.end_object();
}

}  // namespace

void vk_survey_finish() {
    if (!g_vk_survey_on) return;
    std::lock_guard lock(g_lock);
    JsonWriter json;
    json.begin_object();
    json.field("format", "ttyd texture survey 1");
    json.field("note", "a present's work is what is recorded after the previous present; counts are per command (a texture bound at two slots counts once); flags are the NVN builder's raw bits "
                       "(0x1 display, 0x2 video decode, 0x4 image, 0x8 compressible, 0x10 linear, 0x20 sparse, 0x40 linear render target, 0x80 adaptive zcull, 0x100 depth16 prefer fast clear, "
                       "0x200 minimal layout, 0x400 zcull support stencil)");
    json.field("last_present", g_last_present);
    json.field("commands_total", g_commands_total);
    json.key("windows").begin_array();
    for (const Window& w : g_windows) json.begin_object().field("from", w.from).field("to", w.to).field("presents_seen", w.presents).field("signatures_dropped", w.commands_dropped).field("events_dropped", w.events_dropped).end_object();
    json.end_array();
    json.key("window_textures_presented").begin_object();
    for (const auto& [id, n] : g_window_textures) json.field(std::to_string(id), n);
    json.end_object();
    json.key("window_crops").begin_array();
    for (const auto& [crop, n] : g_window_crops) json.begin_object().key("crop").begin_array().value(crop[0]).value(crop[1]).value(crop[2]).value(crop[3]).end_array().field("presents", n).end_object();
    json.end_array();
    json.key("textures").begin_array();
    for (const auto& [id, t] : g_textures) {
        json.begin_object();
        json.field("id", t.id).field("target", t.target).field("format", t.format).field("width", t.width).field("height", t.height).field("depth", t.depth).field("levels", t.levels).field("samples", t.samples);
        json.field("flags", hex(t.flags)).field("stride", t.stride).field("pool", t.pool).field("cpu_visible", t.cpu_visible).field("virtual_pool", t.virtual_pool).field("pool_offset", hex(t.offset)).field("storage_size", t.size);
        json.field("vk_format", t.vk_format).field("vk_usage", hex(t.vk_usage)).field("image_levels", t.image_levels).field("image_layers", t.image_layers);
        json.key("image_users").begin_array();
        for (const u32 user : t.image_users) json.value(user);
        json.end_array();
        json.field("first_use", t.first_use == SurveyUse::Count ? "none" : survey_use_name(t.first_use)).field("first_present", t.first_present).field("first_ordinal", t.first_ordinal);
        json.field("gpu_written", t.gpu_written).field("possible_gpu_write", t.gpu_written).field("first_gpu_write_present", t.first_write_present);
        json.key("total");
        write_counts(json, t.total);
        json.key("windows").begin_array();
        for (const Counts& c : t.windows) write_counts(json, c);
        json.end_array();
        json.end_object();
    }
    json.end_array();
    json.key("window_data").begin_array();
    for (const Window& w : g_windows) {
        json.begin_object().field("from", w.from).field("to", w.to);
        json.key("commands").begin_array();
        for (const auto& [key, s] : w.commands) {
            json.begin_object();
            json.field("kind", s.dispatch ? "dispatch" : "draw").field("count", s.count).field("first_present", s.first_present).field("first_ordinal", s.first_ordinal);
            if (s.dispatch) json.key("groups").begin_array().value(s.groups[0]).value(s.groups[1]).value(s.groups[2]).end_array();
            json.key("stages").begin_array();
            for (const SurveyStage& st : s.stages) json.begin_object().field("kind", shader_kind_name(st.kind)).field("hash", st.hash).field("bindless", st.bindless).field("c2_indirect", st.c2_indirect).end_object();
            json.end_array();
            json.key("colors").begin_array();
            for (const SigTarget& t : s.colors) json.begin_object().field("id", t.id).field("level", t.level).field("layer", t.layer).field("layers", t.layers).end_object();
            json.end_array();
            if (s.has_depth) json.key("depth").begin_object().field("id", s.depth.id).field("level", s.depth.level).field("layer", s.depth.layer).field("layers", s.depth.layers).end_object();
            json.key("bindings").begin_array();
            for (const SigBinding& b : s.bindings)
                json.begin_object().field("stage", shader_kind_name(static_cast<ShaderKind>(b.stage))).field("slot", b.slot).field("image", b.image).field("descriptor", b.descriptor).field("texture", b.texture)
                    .field("base_level", b.base_level).field("level_count", b.level_count).field("base_layer", b.base_layer).field("layer_count", b.layer_count).end_object();
            json.end_array();
            if (!s.dispatch) {
                const SurveyCommand& c = s.state;
                json.key("state").begin_object().field("mode", c.mode).field("vertices", c.count).field("instances", c.instances).field("indexed", c.indexed);
                json.field("base_vertex", static_cast<s64>(c.base_vertex)).field("base_instance", c.base_instance).field("channel_mask", c.channel_mask);
                json.field("depth_write_enabled", c.writes_depth).field("stencil_write_enabled", c.writes_stencil);
                json.key("viewport").begin_array().value(c.viewport[0]).value(c.viewport[1]).value(c.viewport[2]).value(c.viewport[3]).end_array();
                json.field("viewport_set", c.viewport_set);
                json.key("depth_range").begin_array().value(c.depth_range[0]).value(c.depth_range[1]).end_array();
                json.key("scissor").begin_array().value(c.scissor[0]).value(c.scissor[1]).value(c.scissor[2]).value(c.scissor[3]).end_array();
                json.field("scissor_set", c.scissor_set).field("viewport_count", c.viewport_count).field("line_width", c.line_width).field("point_size", c.point_size);
                json.key("polygon_offset").begin_array().value(c.polygon_offset_factor).value(c.polygon_offset_units).value(c.polygon_offset_clamp).end_array();
                json.field("polygon_word", hex(c.polygon_word)).field("depth_stencil0", hex(c.depth_stencil0)).field("multisample_set", c.multisample_set).field("blend_enables", hex(c.blend_enables)).field("primitive_restart", c.primitive_restart);
                json.end_object();
            }
            json.end_object();
        }
        json.end_array();
        json.key("events").begin_array();
        for (const auto& [key, e] : w.events) json.begin_object().field("kind", e.kind).field("textures", e.textures).field("detail", e.detail).field("count", e.count).field("first_present", e.first_present).end_object();
        json.end_array();
        json.end_object();
    }
    json.end_array();
    json.end_object();
    std::error_code ignored;
    fs::create_directories(g_file.parent_path(), ignored);
    write_text(g_file, json.text());
    g_written_bytes = json.text().size();
    g_vk_survey_on = false;  // written once: nothing after it is recorded (the report is written next)
}

void vk_survey_report(JsonWriter& json) {
    std::lock_guard lock(g_lock);
    if (g_file.empty()) return;
    u64 gpu_written = 0;
    for (const auto& [id, t] : g_textures) gpu_written += t.gpu_written;
    json.key("texture_survey").begin_object().field("file", display(g_file)).field("bytes", g_written_bytes).field("windows", static_cast<u64>(g_windows.size())).field("textures_touched", static_cast<u64>(g_textures.size()));
    json.field("textures_written_by_the_gpu", gpu_written).field("commands_seen", g_commands_total).end_object();
}

}  // namespace ttyd
