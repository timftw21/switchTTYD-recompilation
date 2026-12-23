// ttyd-tool frame and ttyd-tool perf (capture_tool.h).

#include "diagnostics/capture_tool.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <print>
#include <set>

#include "common/json_read.h"
#include "graphics/texel.h"
#include "graphics/vk_png.h"

namespace ttyd {

namespace {

// The newest folder in data/local/debug whose name starts with `prefix` and that holds `file`.
fs::path newest_bundle(const fs::path& root, const std::string& prefix, const char* file) {
    fs::path best;
    fs::file_time_type best_time{};
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(root, ec)) {
        if (!entry.is_directory()) continue;
        const std::string name = display(entry.path().filename());
        if (!name.starts_with(prefix) || !fs::is_regular_file(entry.path() / file)) continue;
        const auto t = fs::last_write_time(entry.path() / file, ec);
        if (best.empty() || t > best_time) {
            best = entry.path();
            best_time = t;
        }
    }
    return best;
}

bool whole(double n) { return n >= 0 && n < 0x1p64 && n == std::floor(n); }

bool load_json(const fs::path& path, JsonValue& out, std::string& error) {
    try {
        const std::vector<u8> bytes = read_file(path);
        if (!json_parse(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()), out, error)) return false;
        if (path.filename() == "perf.json") {
            const double frames = out.number_or("frames", 0);
            if (out.string_or("format") != "ttyd perf capture 1" || !whole(frames) || frames == 0 || !whole(out.number_or("first_present", -1))) {
                error = "invalid performance capture";
                return false;
            }
        } else if (out.string_or("format") != "ttyd frame capture 1" || !whole(out.number_or("present", -1)) ||
                   !out.find("commands") || !out.find("commands")->is_array() || !out.find("images") || !out.find("images")->is_array()) {
            error = "invalid frame capture";
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

void emit(JsonWriter& j, const JsonValue& v) {
    switch (v.kind) {
        case JsonValue::Kind::Null: j.null(); break;
        case JsonValue::Kind::Bool: j.value(v.boolean); break;
        case JsonValue::Kind::Number:
            if (v.number == std::floor(v.number) && std::fabs(v.number) < 9.0e15) j.value(static_cast<s64>(v.number));
            else j.value(v.number);
            break;
        case JsonValue::Kind::String: j.value(v.string); break;
        case JsonValue::Kind::Array:
            j.begin_array();
            for (const JsonValue& e : v.array) emit(j, e);
            j.end_array();
            break;
        case JsonValue::Kind::Object:
            j.begin_object();
            for (const auto& [k, e] : v.object) {
                j.key(k);
                emit(j, e);
            }
            j.end_object();
            break;
    }
}

const JsonValue* member(const JsonValue& v, std::string_view name) { return v.is_object() ? v.find(name) : nullptr; }

// The bundle to read: --bundle, or the newest of the kind.
bool pick_bundle(const InstallPaths& paths, const CaptureToolOptions& options, const char* prefix, const char* file, fs::path& dir, JsonWriter& result) {
    dir = options.bundle.empty() ? newest_bundle(paths.local / "debug", prefix, file) : options.bundle;
    if (dir.empty() || !fs::is_regular_file(dir / file)) {
        result.field("ok", false).field("error", std::format("no {} in {} (take one with {} in ttyd, or run --headless --{}-capture <present>)", file, display(dir.empty() ? paths.local / "debug" : dir),
                                                             std::string(prefix) == "frame" ? "F9" : "F10", prefix));
        return false;
    }
    result.field("bundle", display(dir));
    return true;
}

// ---- frame --------------------------------------------------------------------------------------------------------------------------------

struct Image {
    const JsonValue* json = nullptr;
    std::string name;
    u64 texture = 0;
    u32 level = 0, width = 0, height = 0, bpt = 0, vk_format = 0;
    fs::path raw_png, owner_png;
    u32 first_writer = 0;
    bool presented = false;
    u32 picture[4] = {};  // x, y, width, height of the picture in the image: a window's texture is wider than a 16:9 picture; else (and in a bundle that does not say) the whole image
    // loaded on demand
    bool loaded = false, load_failed = false;
    std::vector<u8> raw, owner;
};

bool load_image(Image& img) {
    if (img.loaded || img.load_failed) return img.loaded;
    u32 w = 0, h = 0, ch = 0;
    std::vector<u8> owner, raw;
    if (img.owner_png.empty() || !vk_png_read_channels(img.owner_png, w, h, ch, owner) || ch != 2 || w != img.width || h != img.height) {
        img.load_failed = true;
        return false;
    }
    if (!img.raw_png.empty()) {
        texel::Desc desc;
        if (!vk_png_read_channels(img.raw_png, w, h, ch, raw) || h != img.height || u64{w} * ch != u64{img.width} * img.bpt ||
            (texel::describe(static_cast<VkFormat>(img.vk_format), desc) && desc.bytes != img.bpt)) {
            img.load_failed = true;
            return false;
        }
    }
    img.owner = std::move(owner);
    img.raw = std::move(raw);
    img.loaded = true;
    return true;
}

std::string texel_text(const Image& img, u32 x, u32 y) {
    if (img.raw.empty() || img.bpt == 0) return "(not read back)";
    texel::Desc desc;
    const VkFormat format = static_cast<VkFormat>(img.vk_format);
    const u8* at = img.raw.data() + (u64{y} * img.width + x) * img.bpt;
    if (!texel::describe(format, desc)) {
        std::string hex;
        for (u32 i = 0; i < img.bpt; ++i) hex += std::format("{:02x}", at[i]);
        return "0x" + hex;
    }
    float v[4];
    texel::decode_one(format, desc, at, v);
    std::string out = "(";
    for (u32 c = 0; c < std::max(desc.channels, 1u) && c < 4; ++c) out += std::format("{}{:.4g}", c ? ", " : "", v[c]);
    return out + ")";
}

const char* stage_tag(const std::string& stage) {
    return stage == "vertex" ? "vs" : stage == "pixel" ? "ps" : stage == "compute" ? "cs" : stage == "tessellation evaluation" ? "ts" : "gs";
}

// One line naming a command: its kind, stages, counts and GPU time.
std::string command_line(const JsonValue& c) {
    std::string text = std::format("#{} {}", static_cast<u64>(c.number_or("index", 0)), c.string_or("kind"));
    if (const JsonValue* state = member(c, "state")) {
        if (const JsonValue* stages = member(*state, "stages"); stages && stages->is_array())
            for (const JsonValue& s : stages->array) text += std::format(" {}={}", stage_tag(s.string_or("stage")), s.string_or("hash").substr(0, 12));
        if (state->find("count")) text += std::format(" count {:.0f}", state->number_or("count", 0));
    }
    if (c.find("gpu_us")) text += std::format(", {:.1f} us", c.number_or("gpu_us", 0));
    text += std::format(", {:.0f} texels changed", c.number_or("texels_changed", 0));
    return text;
}

int frame_pixel(const JsonValue& cap, std::map<std::string, Image>& images, const std::vector<const JsonValue*>& commands, s32 px, s32 py, JsonWriter& result) {
    const Image* presented = nullptr;
    for (auto& [name, img] : images)
        if (img.presented) presented = &img;
    const JsonValue* pic = member(cap, "presented");
    if (!presented || !pic) {
        result.field("ok", false).field("error", "the capture has no presented image that was written in the frame");
        return 1;
    }
    const double pw = pic->number_or("width", presented->width), ph = pic->number_or("height", presented->height);
    if (!whole(pw) || !whole(ph) || pw > UINT32_MAX || ph > UINT32_MAX || px < 0 || py < 0 || px >= pw || py >= ph) {
        result.field("ok", false).field("error", std::format("the pixel {},{} is outside the {}x{} picture", px, py, pw, ph));
        return 1;
    }
    double u = (px + 0.5) / pw, v = (py + 0.5) / ph;
    std::string key = presented->name;
    std::set<std::string> seen;
    result.field("pixel", std::format("{},{}", px, py)).key("chain").begin_array();
    std::string end;
    for (int depth = 0; depth < 12; ++depth) {
        auto it = images.find(key);
        if (it == images.end() || !seen.insert(key).second) break;
        Image& img = it->second;
        if (!load_image(img)) {
            result.end_array().field("ok", false).field("error", img.name + ": missing or inconsistent owner map or texel data");
            return 1;
        }
        const u32 x = img.picture[0] + std::min<u32>(static_cast<u32>(u * img.picture[2]), img.picture[2] - 1), y = img.picture[1] + std::min<u32>(static_cast<u32>(v * img.picture[3]), img.picture[3] - 1);
        const u64 at = u64{y} * img.width + x;
        u32 owner = img.owner[at * 2] | (u32{img.owner[at * 2 + 1]} << 8);
        result.begin_object().field("image", img.name).field("x", x).field("y", y).field("value", texel_text(img, x, y)).field("owner", owner);
        if (owner == 0 || owner > commands.size()) {
            // Unchanged in this frame. The commands whose region (scissor and viewport) covers the texel may have written the value it already held (a static picture redrawn the
            // same): the last of them that shaded fragments is taken as the owner, marked as assumed.
            result.key("covered_by").begin_array();
            u32 assumed = 0;
            bool covered = false;
            for (const JsonValue* c : commands)
                if (const JsonValue* writes = member(*c, "writes"); writes && writes->is_array())
                    for (const JsonValue& w : writes->array) {
                        const JsonValue* r = member(w, "region");
                        if (w.string_or("image") != img.name || !r || !r->is_array() || r->array.size() != 4) continue;
                        const double rx = r->array[0].number, ry = r->array[1].number, rw = r->array[2].number, rh = r->array[3].number;
                        if (x < rx || x >= rx + rw || y < ry || y >= ry + rh) continue;
                        result.value(command_line(*c));
                        covered = true;
                        const JsonValue* st = member(*c, "statistics");
                        if (!st || !c->string_or("kind").starts_with("draw") || st->number_or("fragment_invocations", 1) > 0) assumed = static_cast<u32>(c->number_or("index", 0));  // (a dispatch shades no fragments)
                    }
            result.end_array();
            if (assumed == 0 || assumed > commands.size()) {
                result.end_object();
                end = covered ? "the texel was not changed in this frame and none of the draws whose region covers it (covered_by) shaded a fragment: it holds what an earlier frame (or the start of this one) left"
                              : "the texel was not changed in this frame and no command's region covers it: it holds what an earlier frame (or the start of this one) left";
                break;
            }
            owner = assumed;
            result.field("owner_assumed", owner).field("assumed_because", "unchanged in this frame: the last command that covers the texel and shaded fragments (it may have written the same value; a depth test or a discard may have kept it out)");
        }
        const JsonValue& c = *commands[owner - 1];
        result.field("command", command_line(c));
        if (const JsonValue* state = member(c, "state")) {
            if (const JsonValue* blend = member(*state, "blend")) {
                result.key("blend");
                emit(result, *blend);
            }
            if (const JsonValue* d = member(*state, "depth")) {
                result.key("depth");
                emit(result, *d);
            }
        }
        // the next image: one the owner sampled that the frame wrote before it, closest in aspect ratio
        const Image* next = nullptr;
        double best = 1e9;
        if (const JsonValue* sampled = member(c, "samples_textures"); sampled && sampled->is_array())
            for (const JsonValue& t : sampled->array)
                for (auto& [name, other] : images) {
                    if (&other == &img || other.texture != static_cast<u64>(t.number) || other.level != 0 || other.first_writer == 0 || other.first_writer >= owner) continue;
                    const double ratio = std::fabs(std::log((static_cast<double>(other.width) / other.height) / (static_cast<double>(img.width) / img.height)));
                    if (ratio < best) {
                        best = ratio;
                        next = &other;
                    }
                }
        if (const JsonValue* sampled = member(c, "samples_textures"); sampled && sampled->is_array()) {
            result.key("samples").begin_array();
            for (const JsonValue& t : sampled->array) result.value(static_cast<u64>(t.number));
            result.end_array();
        }
        result.end_object();
        if (!next) {
            bool self = false;
            if (const JsonValue* sampled = member(c, "samples_textures"); sampled && sampled->is_array())
                for (const JsonValue& t : sampled->array) self = self || static_cast<u64>(t.number) == img.texture;
            const std::string kind = c.string_or("kind");
            end = self ? "the owner samples the image it draws into: the value it read is that image's own earlier contents (a feedback loop)" :
                  kind.starts_with("copy") ? "the owner is a " + kind + ": the value is the copy's source (an upload from memory the CPU or a decoder wrote, or another texture)"
                  : kind.starts_with("clear") ? "the owner is a " + kind + ": the value is the clear value"
                  : member(c, "samples_textures") ? "the owner samples no image this frame wrote before it: its inputs are textures from outside the frame (see `sampled`), its uniform buffers and vertices"
                                                  : "the owner samples no texture: the value comes from its shaders, uniform buffers and vertices";
            break;
        }
        key = next->name;
    }
    result.end_array().field("chain_ends", end);
    result.field("next", "ttyd-tool frame --command <n> prints a command whole (its state, uniform buffers and statistics)");
    result.field("ok", true);
    return 0;
}

}  // namespace

int command_frame(const InstallPaths& paths, const CaptureToolOptions& options, JsonWriter& result) {
    fs::path dir;
    if (!pick_bundle(paths, options, "frame", "capture.json", dir, result)) return 1;
    JsonValue cap;
    std::string error;
    if (!load_json(dir / "capture.json", cap, error)) {
        result.field("ok", false).field("error", "capture.json: " + error);
        return 1;
    }
    std::vector<const JsonValue*> commands;
    for (const JsonValue& c : cap.find("commands")->array) {
        if (c.number_or("index", 0) != static_cast<double>(commands.size() + 1)) {
            result.field("ok", false).field("error", "invalid command index");
            return 1;
        }
        if (const auto* samples = member(c, "samples_textures"))
            for (const auto& sample : samples->array)
                if (!sample.is_number() || !whole(sample.number)) {
                    result.field("ok", false).field("error", "invalid sampled texture ID");
                    return 1;
                }
        commands.push_back(&c);
    }
    std::map<std::string, Image> images;
    if (const JsonValue* list = member(cap, "images"); list && list->is_array())
        for (const JsonValue& e : list->array) {
            if (e.find("not_read_back")) continue;
            Image img;
            img.json = &e;
            img.name = e.string_or("name");
            auto field = [&](const char* name, u32& dest, u32 fallback = 0) {
                const double value = e.find(name) ? e.number_or(name, -1) : fallback;
                if (!whole(value) || value > UINT32_MAX) return false;
                dest = static_cast<u32>(value);
                return true;
            };
            u32 slices = 0;
            const double texture = e.number_or("texture", -1);
            if (img.name.empty() || images.contains(img.name) || !whole(texture) || !field("level", img.level) || !field("width", img.width) ||
                !field("height", img.height) || !field("slices", slices, 1) || !field("bytes_per_texel", img.bpt) || !field("vk_format", img.vk_format) ||
                !img.width || !img.height || !slices || img.height > UINT32_MAX / slices || img.vk_format > INT32_MAX ||
                !whole(e.number_or("texels_changed", 0))) {
                result.field("ok", false).field("error", "invalid capture image metadata");
                return 1;
            }
            img.texture = static_cast<u64>(texture);
            img.height *= slices;
            img.picture[2] = img.width, img.picture[3] = img.height;
            if (const JsonValue* p = member(e, "picture")) {
                bool valid = p->is_array() && p->array.size() == 4;
                for (size_t i = 0; valid && i < 4; ++i) {
                    valid = p->array[i].is_number() && whole(p->array[i].number) && p->array[i].number <= UINT32_MAX;
                    if (valid) img.picture[i] = static_cast<u32>(p->array[i].number);
                }
                if (!valid || !img.picture[2] || !img.picture[3] || u64{img.picture[0]} + img.picture[2] > img.width || u64{img.picture[1]} + img.picture[3] > img.height) {
                    result.field("ok", false).field("error", "invalid capture image metadata");
                    return 1;
                }
            }
            // the bundle records paths from the game's working directory; the file in the bundle's images folder wins, wherever the reader runs
            auto in_bundle = [&dir](const std::string& recorded) -> fs::path {
                if (recorded.empty()) return {};
                const size_t slash = recorded.find_last_of("/\\");
                const fs::path local = dir / "images" / utf8_path(slash == std::string::npos ? recorded : recorded.substr(slash + 1));
                std::error_code ec;
                return fs::exists(local, ec) ? local : utf8_path(recorded);
            };
            img.raw_png = in_bundle(e.string_or("raw_png"));
            img.owner_png = in_bundle(e.string_or("owner_raw_png"));
            img.presented = e.bool_or("presented", false);
            images[img.name] = std::move(img);
        }
    // the first command that changed each image
    for (const JsonValue* c : commands)
        if (const JsonValue* writes = member(*c, "writes"); writes && writes->is_array())
            for (const JsonValue& w : writes->array) {
                auto it = images.find(w.string_or("image"));
                if (it != images.end() && w.number_or("texels_changed", 0) > 0 && it->second.first_writer == 0) it->second.first_writer = static_cast<u32>(c->number_or("index", 0));
            }
    result.field("present", static_cast<u64>(cap.number_or("present", 0))).field("started_at", cap.string_or("started_at")).field("trigger", cap.string_or("trigger"));
    if (options.pixel_x >= 0) return frame_pixel(cap, images, commands, options.pixel_x, options.pixel_y, result);
    if (options.command >= 0) {
        if (options.command < 1 || static_cast<size_t>(options.command) > commands.size()) {
            result.field("ok", false).field("error", std::format("the capture has commands 1 to {}", commands.size()));
            return 1;
        }
        result.key("command_record");
        emit(result, *commands[static_cast<size_t>(options.command) - 1]);
        result.field("ok", true);
        return 0;
    }
    result.field("commands", static_cast<u64>(commands.size()));
    if (const JsonValue* passes = member(cap, "passes"); passes && passes->is_array()) result.field("passes", static_cast<u64>(passes->array.size()));
    result.field("images_written", static_cast<u64>(images.size()));
    if (const JsonValue* problems = member(cap, "problems"); problems && problems->is_array()) {
        std::map<std::string, u64> by_kind;
        for (const JsonValue& p : problems->array) ++by_kind[p.string_or("kind")];
        result.key("problem_counts").begin_object();
        for (const auto& [k, n] : by_kind) result.field(k, n);
        result.end_object().key("problems").begin_array();
        for (size_t i = 0; i < problems->array.size() && i < 30; ++i) result.value(std::format("[{:.0f}] {}", problems->array[i].number_or("severity", 3), problems->array[i].string_or("text")));
        result.end_array();
    }
    if (const JsonValue* probe = member(cap, "probe")) {
        result.key("probe");
        emit(result, *probe);
    }
    result.key("images").begin_array();
    for (const auto& [name, img] : images)
        result.begin_object().field("name", name).field("texels_changed", static_cast<u64>(img.json->number_or("texels_changed", 0))).field("first_writer", img.first_writer).field("presented", img.presented).end_object();
    result.end_array();
    result.field("summary", display(dir / "summary.txt")).field("ok", true);
    return 0;
}

// ---- perf ---------------------------------------------------------------------------------------------------------------------------------

namespace {

// name -> number from an array of objects
std::map<std::string, double> table(const JsonValue& root, std::string_view array, std::string_view name_field, std::string_view value_field) {
    std::map<std::string, double> out;
    if (const JsonValue* list = member(root, array); list && list->is_array())
        for (const JsonValue& e : list->array) out[e.string_or(name_field)] = e.number_or(value_field, 0);
    return out;
}

double at_path(const JsonValue& root, std::string_view object, std::string_view field) {
    const JsonValue* o = member(root, object);
    return o ? o->number_or(field, 0) : 0;
}

}  // namespace

int command_perf(const InstallPaths& paths, const CaptureToolOptions& options, JsonWriter& result) {
    fs::path dir;
    if (!pick_bundle(paths, options, "perf", "perf.json", dir, result)) return 1;
    JsonValue p;
    std::string error;
    if (!load_json(dir / "perf.json", p, error)) {
        result.field("ok", false).field("error", "perf.json: " + error);
        return 1;
    }
    result.field("first_present", static_cast<u64>(p.number_or("first_present", 0))).field("frames", static_cast<u64>(p.number_or("frames", 0))).field("started_at", p.string_or("started_at"));
    for (const char* key : {"verdict", "frame_interval_ms", "gpu_ms_per_frame", "process"})
        if (const JsonValue* v = member(p, key)) {
            result.key(key);
            emit(result, *v);
        }
    result.key("threads").begin_array();
    if (const JsonValue* threads = member(p, "threads"); threads && threads->is_array())
        for (size_t i = 0; i < threads->array.size() && i < 10; ++i) {
            const JsonValue& t = threads->array[i];
            result.begin_object().field("thread", t.string_or("thread")).field("busy_median_ms", at_path(t, "busy_ms_per_frame", "median")).field("busy_p95_ms", at_path(t, "busy_ms_per_frame", "p95"));
            if (const JsonValue* zones = member(t, "zones"); zones && zones->is_array()) {
                result.key("zones").begin_array();
                for (size_t k = 0; k < zones->array.size() && k < 5; ++k) result.value(std::format("{} {:.2f} ms/frame", zones->array[k].string_or("name"), zones->array[k].number_or("ms_per_frame", 0)));
                result.end_array();
            }
            if (const JsonValue* fns = member(t, "functions_self"); fns && fns->is_array()) {
                result.key("hot").begin_array();
                for (size_t k = 0; k < fns->array.size() && k < 5; ++k) result.value(std::format("{} {:.2f} ms/frame", fns->array[k].string_or("function"), fns->array[k].number_or("ms_per_frame", 0)));
                result.end_array();
            }
            result.end_object();
        }
    result.end_array();
    auto top = [&](const char* key, const char* name_field, const char* value_field, size_t limit) {
        result.key(key).begin_array();
        if (const JsonValue* list = member(p, key); list && list->is_array())
            for (size_t i = 0; i < list->array.size() && i < limit; ++i) result.value(std::format("{:.3f} ms/frame  {}", list->array[i].number_or(value_field, 0), list->array[i].string_or(name_field)));
        result.end_array();
    };
    top("systems_on_cpu", "system", "ms_per_frame", 12);
    top("functions_self", "function", "ms_per_frame", 15);
    if (const JsonValue* gpu = member(p, "gpu"); gpu && member(*gpu, "programs")) {
        result.key("gpu_programs").begin_array();
        const JsonValue& programs = *member(*gpu, "programs");
        for (size_t i = 0; i < programs.array.size() && i < 10; ++i) result.value(std::format("{:.3f} ms/frame  {} {}", programs.array[i].number_or("per_frame_ms", 0), programs.array[i].string_or("kind"), programs.array[i].string_or("name")));
        result.end_array();
    }
    if (const JsonValue* hitches = member(p, "hitches"); hitches && hitches->is_array()) {
        result.field("hitch_count", static_cast<u64>(hitches->array.size())).key("hitches").begin_array();
        for (size_t i = 0; i < hitches->array.size() && i < 8; ++i) emit(result, hitches->array[i]);
        result.end_array();
    }
    if (!options.baseline.empty()) {
        JsonValue b;
        fs::path bfile = options.baseline / "perf.json";
        if (!load_json(bfile, b, error)) {
            result.field("ok", false).field("error", std::format("the baseline {}: {}", display(bfile), error));
            return 1;
        }
        result.key("against_baseline").begin_object().field("baseline", display(options.baseline));
        auto delta = [&](const char* label, double now, double then) { result.key(label).begin_object().field("now", now).field("baseline", then).field("change", now - then).end_object(); };
        delta("frame_interval_median_ms", at_path(p, "frame_interval_ms", "median"), at_path(b, "frame_interval_ms", "median"));
        delta("frame_interval_p99_ms", at_path(p, "frame_interval_ms", "p99"), at_path(b, "frame_interval_ms", "p99"));
        delta("gpu_busy_median_ms", at_path(p, "gpu_ms_per_frame", "busy_median"), at_path(b, "gpu_ms_per_frame", "busy_median"));
        const auto systems_now = table(p, "systems_on_cpu", "system", "ms_per_frame"), systems_then = table(b, "systems_on_cpu", "system", "ms_per_frame");
        std::set<std::string> names;
        for (const auto& [k, v] : systems_now) names.insert(k);
        for (const auto& [k, v] : systems_then) names.insert(k);
        std::vector<std::pair<double, std::string>> changes;
        for (const std::string& n : names) {
            const double a = systems_now.count(n) ? systems_now.at(n) : 0, c = systems_then.count(n) ? systems_then.at(n) : 0;
            changes.push_back({a - c, std::format("{:+.3f} ms/frame  {} ({:.3f} -> {:.3f})", a - c, n, c, a)});
        }
        std::sort(changes.begin(), changes.end(), [](const auto& x, const auto& y) { return std::fabs(x.first) > std::fabs(y.first); });
        result.key("systems").begin_array();
        for (size_t i = 0; i < changes.size() && i < 12; ++i) result.value(changes[i].second);
        result.end_array().end_object();
    }
    result.field("summary", display(dir / "summary.txt")).field("ok", true);
    return 0;
}

}  // namespace ttyd
