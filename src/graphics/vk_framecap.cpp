// The frame capture (vk_framecap.h).

#include "graphics/vk_framecap.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <print>
#include <set>
#include <thread>
#include <tuple>
#include "diagnostics/perf.h"
#include "graphics/nvn.h"
#include "graphics/nvn_internal.h"
#include "graphics/texel.h"
#include "graphics/vk_diag.h"
#include "graphics/vk_draw.h"
#include "graphics/vk_png.h"
#include "graphics/vk_resources.h"
#include "graphics/vk_state.h"

#ifdef _WIN32
#include <io.h>
#define NOUSER
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ttyd {

namespace {

using Clock = std::chrono::steady_clock;

enum class Phase : u8 { Idle, Armed, Recording, Writing };

struct ImageKey {
    u64 texture = 0;
    u32 level = 0, layer = 0;
    auto operator<=>(const ImageKey&) const = default;
};

struct Region {
    u32 x = 0, y = 0, w = 0, h = 0;
};

struct ImageInfo {
    ImageKey key;
    u32 nvn_format = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    u32 width = 1, height = 1, slices = 1;  // the level; slices of a 3D level are stacked as rows
    u32 bpt = 0;                            // bytes per texel of the copy
    u32 texture_width = 0, texture_height = 0, texture_depth = 0, levels = 1, layers = 1, target = 0;
    float scale = 1;                        // the internal-resolution factor of the image (VkImageRec::scale): width and height are the image's, texture_width and texture_height the NVN texture's
    Region picture;                         // the part of the level that is the picture, in memory rows: the window's crop in its own textures, which are wider than a 16:9 picture (w 0: all of it)
    bool probe_history = true;              // the GPU probed the texel `picture` leads to (not in a capture that began before the window's crop was known)
    bool tracked = false;                   // read back (not compressed, not multisampled, a format the copy gives in whole texels)
    std::string why_not;
    u32 rows() const { return height * slices; }
};

struct Write {
    ImageKey key;
    Region region;
    NvnTexture* texture = nullptr;  // alive while its command is recorded
    s32 slot = -1;                  // its 16 words in the stats buffer (the GPU diff's result)
};

// An image the frame writes, on the GPU: its contents as the last command left them (`shadow`, the whole level) and the command that last changed each texel (`owner`, a word per
// texel). capture_diff.comp keeps both; they are read back once, at the end of the frame.
struct GpuImage {
    ImageInfo info;
    VkOwnedBuffer shadow, owner;
    bool initial_pending = false;
    u32 probe_x = ~0u, probe_y = ~0u;  // memory coordinates of the probe in this image
};

// capture_diff.comp's push constants
struct DiffPush {
    u64 current, shadow, owner, stats;
    u32 rx, ry, rw, rh, width, bpt, command, nan_mode, probe_x, probe_y, mask, pad;
};
static_assert(sizeof(DiffPush) == 80);

const u32 kDiffSpirv[] =
#include "capture_diff.comp.spv.inc"
    ;

struct CommandRec {
    u32 index = 0;
    std::string kind;
    FcCommand type = FcCommand::Draw;
    u32 pass = 0;
    std::string detail;  // JSON object text, or empty
    std::vector<FcUniform> uniforms;
    std::vector<Write> writes;
    std::vector<u64> sampled;                         // texture ids
    std::vector<std::pair<u32, u32>> sampled_levels;  // beside `sampled`: the first level and the count its view covers
    s32 stats_query = -1, time_query = -1;
    bool stencil = false;  // a draw that can change the stencil plane, which is not read back (a depth and stencil image's depth is)
};

struct PassRec {
    u32 index = 0, first_command = 0;
    std::vector<ImageKey> colors;
    bool has_depth = false;
    ImageKey depth;
};

struct Recording;
struct ReadbackSpan { u64 source, file, bytes; };
struct ReadbackPage {
    VkOwnedBuffer buffer;
    u64 used = 0;
    std::vector<ReadbackSpan> spans;
    std::atomic<bool> busy{false};
    ~ReadbackPage() { vk_destroy_buffer(buffer); }
};

enum class JobType : u8 { Start, Page, Baseline, Undefined, After, Final, Owner, Presented, Sampled, Uniform, Stats, Finish };
struct Job {
    JobType type = JobType::After;
    std::shared_ptr<ReadbackPage> page;
    u64 bytes = 0;
    u64 file_offset = 0;
    const u8* data = nullptr;  // file-backed pixels, valid while producing the bundle
    ImageInfo info;
    Region region;
    u32 command = 0;
    s32 slot = -1;  // After (deep): the command's slot in the stats buffer
    VkFormat decoded_format = VK_FORMAT_UNDEFINED;  // Sampled through a blit: the format of the bytes
    std::shared_ptr<Recording> rec;
};

// What the recording thread keeps for the frame; handed to the writer whole with the Finish job.
struct Recording {
    FrameCaptureRequest request;
    fs::path dir;
    std::vector<Job> snapshots;
    std::array<std::shared_ptr<ReadbackPage>, 4> pages{};
    ReadbackPage* page = nullptr;
    VkQueueData* page_queue = nullptr;
    u32 next_page = 0;
    std::atomic<u32> pending_pages{1};  // the final submission and all of its readback pages
    u64 frame = 0;           // the present that shows the captured work
    std::string started_at;  // local time
    Clock::time_point started{};
    std::vector<CommandRec> commands;
    std::vector<PassRec> passes;
    std::map<ImageKey, ImageInfo> images;  // every image a command wrote (tracked or not)
    std::set<ImageKey> baselined;
    std::map<u64, NvnTexture*> sampled;    // by texture id
    s32 current = -1;
    VkQueryPool stats_pool = VK_NULL_HANDLE, time_pool = VK_NULL_HANDLE;
    u32 stats_used = 0, time_used = 0;
    bool flip = true;
    ImageKey window_key;
    bool window_known = false;
    std::array<u32, 4> crop{};  // the window's at the start of the capture, the game's texels (all 0: not known yet, or the whole texture)
    u64 readback_bytes = 0, diffed_bytes = 0;
    u64 readback_limit = 32ull << 20, spool_size = 0, stats_offset = 0, batch_diff_bytes = 0;
    double frame_ms = 0;  // the captured frame's recording, start to end (the game waits that long)
    u32 sampled_written = 0, sampled_skipped = 0;
    u32 uniform_reads = 0, uniform_unread = 0;  // uniform buffer heads read back, and those without a buffer
    // the GPU diff
    std::map<ImageKey, GpuImage> gpu;
    VkOwnedBuffer stats;  // device-local counters, only the used slots are downloaded
    VkOwnedBuffer scratch;
    u32 slots_used = 0, slots_dropped = 0;
};

constexpr u32 kSlots = 65536, kSlotWords = 16;
constexpr u32 kStatsQueries = 4096, kTimeQueries = 8192;
constexpr u32 kStatValues = 7;

std::atomic<Phase> g_phase{Phase::Idle};
std::mutex g_lock;  // the request, the status
FrameCaptureRequest g_request;
std::string g_status;
Clock::time_point g_status_until{};
std::vector<std::string> g_bundles;
std::atomic<u64> g_completed_present{0};
std::shared_ptr<Recording> g_rec;  // the recording thread's while recording

// ---- the writer thread ----------------------------------------------------------------------------------------------------------------------

std::mutex g_writer_lock;
std::condition_variable g_writer_cv;
std::deque<Job> g_jobs;
bool g_writer_started = false;

// Completed transfers go straight to a temporary file so the game can reuse
// staging memory while the capture writer still has a frame of PNGs to encode.
class CaptureSpool {
    std::FILE* file_ = nullptr;
    const u8* view_ = nullptr;
    size_t length_ = 0;
    u64 cursor_ = 0;
public:
    explicit CaptureSpool(const fs::path& dir) {
        const auto path = dir / "readback.tmp";
#ifdef _WIN32
        file_ = _wfopen(path.c_str(), L"w+bxTD");
#else
        file_ = std::fopen(path.c_str(), "w+bx");
        if (file_) ::unlink(path.c_str());
#endif
        if (!file_) fail("cannot open capture scratch file in {}", display(dir));
    }
    ~CaptureSpool() {
#ifdef _WIN32
        if (view_) UnmapViewOfFile(view_);
#else
        if (view_) munmap(const_cast<u8*>(view_), length_);
#endif
        std::fclose(file_);
    }
    void write(u64 offset, const void* bytes, size_t n) {
        if (offset != cursor_) {
#ifdef _WIN32
            if (_fseeki64(file_, static_cast<s64>(offset), SEEK_SET)) fail("capture scratch seek failed");
#else
            if (fseeko(file_, static_cast<off_t>(offset), SEEK_SET)) fail("capture scratch seek failed");
#endif
        }
        if (std::fwrite(bytes, 1, n, file_) != n) fail("capture scratch write failed (disk full?)");
        cursor_ = offset + n;
    }
    const u8* map(size_t length) {
        if (std::fflush(file_)) fail("capture scratch flush failed (disk full?)");
        if (!length) return nullptr;
        length_ = length;
#ifdef _WIN32
        const auto mapping = CreateFileMappingW(reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(file_))), nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mapping) {
            view_ = static_cast<const u8*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, length));
            CloseHandle(mapping);
        }
#else
        void* p = mmap(nullptr, length, PROT_READ, MAP_SHARED, fileno(file_), 0);
        if (p != MAP_FAILED) view_ = static_cast<const u8*>(p);
#endif
        if (!view_) fail("cannot map the capture scratch file");
        return view_;
    }
};

void push_job(Job job) {
    {
        std::lock_guard lock(g_writer_lock);
        g_jobs.push_back(std::move(job));
    }
    g_writer_cv.notify_one();
}

void set_status(std::string text, double seconds = 0) {
    std::lock_guard lock(g_lock);
    g_status = std::move(text);
    g_status_until = seconds > 0 ? Clock::now() + std::chrono::milliseconds(static_cast<s64>(seconds * 1000)) : Clock::time_point{};
}

std::string image_name(const ImageInfo& info) {
    std::string name = std::format("t{}", info.key.texture);
    if (info.key.level) name += std::format("-l{}", info.key.level);
    if (info.key.layer) name += std::format("-a{}", info.key.layer);
    std::string format = texel::format_name(info.format);
    for (char& ch : format) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (const size_t pack = format.find("_pack"); pack != std::string::npos) format.resize(pack);
    if (const size_t block = format.find("_block"); block != std::string::npos) format.resize(block);
    name += std::format("-{}-{}x{}", format, info.width, info.height);
    if (info.slices > 1) name += std::format("x{}", info.slices);
    return name;
}

// ---- the writer's state of a capture ----

struct ProbeStep {
    u32 command = 0;
    std::array<float, 4> value{};
};
struct ImageOut {
    std::string name, png, owner_png, raw_png, owner_raw_png, initial_png;
    double min[4] = {}, max[4] = {}, mean[4] = {};
    u64 nan = 0, inf = 0;
    u32 distinct_writers = 0;
};
struct ImageState {
    ImageInfo info;
    texel::Desc desc;
    bool decodable = false;
    ImageOut output;
    bool initial_defined = false;
    bool probe_in = false;
    u32 probe_x = 0, probe_y = 0;  // memory coordinates
    std::array<float, 4> probe_initial{};
    std::array<float, 4> probe_final{};
    u16 probe_owner = 0;
    std::vector<ProbeStep> probe;
    u64 changed_total = 0;
    u32 first_nan_command = 0, last_command = 0;
    std::vector<u32> writers;  // commands that changed a texel, in order
};
struct CmdResult {
    ImageKey key;
    u64 changed = 0, nan_introduced = 0;
    u32 x0 = ~0u, y0 = ~0u, x1 = 0, y1 = 0;  // memory coordinates
    bool read = false;
};
struct UniformDump {
    std::string label;
    u64 address = 0, size = 0;
    std::vector<u32> words;
};
struct SampledOut {
    u64 texture = 0;
    ImageInfo info;
    std::string png, problem;
    bool all_zero = false, uniform = false;
    double min[4] = {}, max[4] = {}, mean[4] = {};
    u32 channels = 0;
};

struct WriterCapture {
    fs::path dir;
    bool flip = true;
    double probe_u = 0.5, probe_v = 0.5;
    std::map<ImageKey, ImageState> images;
    std::map<u32, std::vector<CmdResult>> results;
    std::map<u32, std::vector<UniformDump>> uniforms;
    std::vector<SampledOut> sampled;
    u32 presented_w = 0, presented_h = 0;
    std::string presented_png;
};
WriterCapture g_w;  // the writer thread's

// The probed texel of an image, in memory coordinates: the same fraction of the picture in every image (for an image the picture's size or a scale of it, the same place on screen).
std::pair<u32, u32> probe_texel(const ImageInfo& info, double u, double v, bool flip) {
    const Region p = info.picture.w && info.picture.h ? info.picture : Region{0, 0, info.width, info.height};
    const u32 x = std::min(static_cast<u32>(u * p.w), p.w - 1), y = std::min(static_cast<u32>(v * p.h), p.h - 1);
    return {p.x + x, p.y + (flip ? p.h - 1 - y : y)};
}

ImageState& image_state(const ImageInfo& info) {
    auto [it, inserted] = g_w.images.try_emplace(info.key);
    ImageState& s = it->second;
    if (!inserted) return s;
    s.info = info;
    s.output.name = image_name(info);
    s.decodable = texel::describe(info.format, s.desc);
    if (info.aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
        s.desc = texel::Desc{1, 1, 8, texel::Kind::Uint, false};
        s.decodable = true;
    }
    std::tie(s.probe_x, s.probe_y) = probe_texel(info, g_w.probe_u, g_w.probe_v, g_w.flip);
    s.probe_in = info.slices == 1 && info.probe_history;
    return s;
}

std::array<float, 4> probe_value(const ImageState& s, const u8* bytes) {
    std::array<float, 4> v{};
    if (!s.decodable) return v;
    texel::decode_one(s.info.format, s.desc, bytes + (u64{s.probe_y} * s.info.width + s.probe_x) * s.info.bpt, v.data());
    return v;
}

// Preview rows are converted, measured and compressed in picture order.
void write_preview(const fs::path& path, const ImageInfo& info, const texel::Desc& desc, const u8* bytes, bool flip,
                   double* mins = nullptr, double* maxs = nullptr, double* means = nullptr, u64* nan = nullptr, u64* inf = nullptr,
                   u64 stride = 0) {
    const u32 ch = desc.channels;
    if (!stride) stride = u64{info.width} * desc.bytes;
    std::array<double, 4> lo, hi, sum{};
    lo.fill(1e300);
    hi.fill(-1e300);
    u64 counted[4]{};
    vk_png_write_rows(path, info.width, info.rows(), 3, 2, [&](u32 y, std::span<u8> rgb) {
        const u8* row = bytes + (flip && info.slices == 1 ? info.rows() - 1 - y : y) * stride;
        for (u32 x = 0; x < info.width; ++x) {
            float v[4];
            texel::decode_one(info.format, desc, row + size_t{x} * desc.bytes, v);
            bool has_nan = false;
            for (u32 c = 0; c < ch; ++c) {
                if (std::isnan(v[c])) { has_nan = true; if (nan) ++*nan; }
                else if (std::isinf(v[c])) { if (inf) ++*inf; }
                else if (mins) {
                    lo[c] = std::min<double>(lo[c], v[c]);
                    hi[c] = std::max<double>(hi[c], v[c]);
                    sum[c] += v[c];
                    ++counted[c];
                }
            }
            for (u32 c = 0; c < 3; ++c) {
                const u32 source = ch == 1 ? 0 : c;
                rgb[3 * x + c] = has_nan ? (c == 1 ? 0 : 255) : source < ch ? texel::preview_byte(v[source], desc.kind, texel::preview_as_float(info.format, desc)) : 0;
            }
        }
    });
    if (mins) for (u32 c = 0; c < ch; ++c) {
        mins[c] = counted[c] ? lo[c] : 0;
        maxs[c] = counted[c] ? hi[c] : 0;
        means[c] = counted[c] ? sum[c] / static_cast<double>(counted[c]) : 0;
    }
}

bool write_raw(const fs::path& path, const ImageInfo& info, const u8* bytes, bool flip) {
    const u32 bpt = info.bpt, channels = std::min(bpt, 4u);
    if (!bpt || bpt % channels) return false;
    vk_png_write_rows(path, info.width * (bpt / channels), info.rows(), channels, 1, [&](u32 y, std::span<u8> row) {
        std::memcpy(row.data(), bytes + (flip && info.slices == 1 ? info.rows() - 1 - y : y) * row.size(), row.size());
    });
    return true;
}

std::array<u8, 3> owner_colour(u32 command) {
    if (command == 0) return {0, 0, 0};
    u32 x = command * 2654435761u;
    x ^= x >> 15;
    x *= 2246822519u;
    x ^= x >> 13;
    return {static_cast<u8>(64 + (x & 0xBF)), static_cast<u8>(64 + ((x >> 8) & 0xBF)), static_cast<u8>(64 + ((x >> 16) & 0xBF))};
}

void write_owner(const fs::path& preview, const fs::path& raw, const ImageState& s, const u32* words, bool flip) {
    const u32 w = s.info.width, h = s.info.rows();
    auto write = [&](const fs::path& path, u32 channels) {
        vk_png_write_rows(path, w, h, channels, 1, [&](u32 y, std::span<u8> row) {
            const u32* src = words + u64{flip && s.info.slices == 1 ? h - 1 - y : y} * w;
            for (u32 x = 0; x < w; ++x) {
                const u16 o = static_cast<u16>(std::min(src[x], 0xffffu));
                if (channels == 2) {
                    row[2*x] = static_cast<u8>(o);
                    row[2*x+1] = static_cast<u8>(o >> 8);
                } else std::ranges::copy(owner_colour(o), row.begin() + 3*x);
            }
        });
    };
    write(preview, 3);
    write(raw, 2);
}

void writer_baseline(Job& job, bool defined) {
    ImageState& s = image_state(job.info);
    if (!defined) return;
    const auto* bytes = job.data;
    s.initial_defined = true;
    if (s.decodable) {
        const fs::path path = g_w.dir / "images" / (s.output.name + "-initial.png");
        write_preview(path, s.info, s.desc, bytes, g_w.flip);
        s.output.initial_png = display(path);
    }
    if (s.probe_in) s.probe_initial = probe_value(s, bytes);
}

// The image as the frame left it (its shadow on the GPU, read back at the end).
void writer_final(Job& job) {
    ImageState& s = image_state(job.info);
    auto& o = s.output;
    const auto* bytes = job.data;
    s.probe_final = probe_value(s, bytes);
    const auto dir = g_w.dir / "images";
    if (s.decodable) {
        const auto png = dir / (o.name + ".png");
        write_preview(png, s.info, s.desc, bytes, g_w.flip, o.min, o.max, o.mean, &o.nan, &o.inf);
        o.png = display(png);
    }
    const auto raw = dir / (o.name + ".raw.png");
    if (write_raw(raw, s.info, bytes, g_w.flip)) o.raw_png = display(raw);
}

// The command that last changed each texel (32-bit words on the GPU, 16 bits here).
void writer_owner(Job& job) {
    ImageState& s = image_state(job.info);
    const u32* words = reinterpret_cast<const u32*>(job.data);
    s.probe_owner = static_cast<u16>(std::min(words[u64{s.probe_y} * s.info.width + s.probe_x], 0xffffu));
    const auto dir = g_w.dir / "images";
    const auto preview = dir / (s.output.name + "-owner.png"), raw = dir / (s.output.name + "-owner.raw.png");
    write_owner(preview, raw, s, words, g_w.flip);
    s.output.owner_png = display(preview);
    s.output.owner_raw_png = display(raw);
}

// Shift+F9: the region a command changed, as it was right after it (the region read back, cropped to the box the GPU diff found).
void writer_deep(Job& job, const u32* stats) {
    if (!stats || job.slot < 0) return;
    const u32* st = stats + u64{static_cast<u32>(job.slot)} * kSlotWords;
    if (st[0] == 0) return;
    texel::Desc desc;
    if (!texel::describe(job.info.format, desc) || job.info.slices != 1) return;
    const Region rg = job.region;
    const u32 x0 = std::max(~st[1], rg.x), y0 = std::max(~st[2], rg.y), x1 = std::min(st[3], rg.x + rg.w - 1), y1 = std::min(st[4], rg.y + rg.h - 1);
    if (x1 < x0 || y1 < y0) return;
    ImageInfo crop = job.info;
    crop.width = x1 - x0 + 1;
    crop.height = y1 - y0 + 1;
    const u32 bpt = job.info.bpt;
    const u8* first = job.data + (u64{y0 - rg.y} * rg.w + (x0 - rg.x)) * bpt;
    const u32 picture_y = g_w.flip ? job.info.height - 1 - y1 : y0;
    write_preview(g_w.dir / "draws" / std::format("c{:04}-{}-at{}x{}.png", job.command, image_name(job.info), x0, picture_y),
                  crop, desc, first, g_w.flip, nullptr, nullptr, nullptr, nullptr, nullptr, u64{rg.w} * bpt);
}

void writer_sampled(Job& job) {
    SampledOut out;
    out.texture = job.info.key.texture;
    out.info = job.info;
    const VkFormat format = job.decoded_format != VK_FORMAT_UNDEFINED ? job.decoded_format : job.info.format;
    ImageInfo info = job.info;
    info.format = format;
    texel::Desc desc;
    std::vector<float> values;
    const u8* bytes = job.data;
    const fs::path path = g_w.dir / "sampled" / (image_name(job.info) + ".png");
    if (texel::bc_format(format)) {
        u32 channels = 0, decoded_band = ~0u;
        const u32 block = (format == VK_FORMAT_BC1_RGB_UNORM_BLOCK || format == VK_FORMAT_BC1_RGB_SRGB_BLOCK || format == VK_FORMAT_BC1_RGBA_UNORM_BLOCK || format == VK_FORMAT_BC1_RGBA_SRGB_BLOCK || format == VK_FORMAT_BC4_UNORM_BLOCK) ? 8 : 16;
        const u64 block_row_bytes = u64{(info.width + 3) / 4} * block;
        vk_png_write_rows(path, info.width, info.height, 3, 2, [&](u32 y, std::span<u8> rgb) {
            const u32 from = g_w.flip ? info.height - 1 - y : y, band = from / 4;
            if (band != decoded_band) {
                texel::decode_bc(format, block, bytes + band * block_row_bytes, info.width, std::min(4u, info.height - 4 * band), values, channels);
                decoded_band = band;
            }
            for (u32 x = 0; x < info.width; ++x)
                for (u32 c = 0; c < 3; ++c)
                    rgb[3*x+c] = texel::preview_byte(values[4 * ((from % 4) * info.width + x) + (channels == 1 ? 0 : c)], texel::Kind::Unorm, false);
        });
        out.channels = channels;
        out.png = display(path);
    } else if (texel::describe(format, desc)) {
        info.bpt = desc.bytes;
        write_preview(path, info, desc, bytes, g_w.flip, out.min, out.max, out.mean);
        out.channels = desc.channels;
        out.png = display(path);
        bool uniform = job.bytes >= desc.bytes;
        for (u64 i = desc.bytes; uniform && i + desc.bytes <= job.bytes; i += desc.bytes) uniform = std::memcmp(bytes, bytes + i, desc.bytes) == 0;
        out.uniform = uniform && !std::all_of(bytes, bytes + desc.bytes, [](u8 b) { return b == 0; });
    } else {
        out.problem = std::format("the format {} is not decoded", texel::format_name(format));
    }
    out.all_zero = std::all_of(bytes, bytes + job.bytes, [](u8 b) { return b == 0; });
    g_w.sampled.push_back(std::move(out));
}

void writer_presented(Job& job) {
    const u32 w = job.region.w, h = job.region.h;
    const u8* px = job.data;
    const auto path = g_w.dir / "frame.png";
    vk_png_write_rows(path, w, h, 3, 4, [&](u32 y, std::span<u8> rgb) {
        const u8* row = px + u64{g_w.flip ? h - 1 - y : y} * w * 4;
        for (u32 x = 0; x < w; ++x) std::memcpy(rgb.data() + 3*x, row + 4*x, 3);
    });
    g_w.presented_w = w;
    g_w.presented_h = h;
    g_w.presented_png = display(path);
}

void writer_uniform(const Job& job, const CommandRec& c) {
    const u8* src = job.data;
    for (const auto& u : c.uniforms) {
        const u64 bytes = std::min<u64>(u.size, 256) & ~u64{3};
        if (!u.buffer || !bytes) continue;
        UniformDump d{u.label, u.address, u.size, {}};
        d.words.resize(bytes / 4);
        std::memcpy(d.words.data(), src, bytes);
        src += bytes;
        g_w.uniforms[c.index].push_back(std::move(d));
    }
}

void write_finish(Recording& rec, const u32* stats);

void writer_loop() {
    perf_thread_register("frame capture writer", 0, false);
    std::unique_ptr<CaptureSpool> spool;
    std::string error;
    for (;;) {
        Job job;
        {
            std::unique_lock lock(g_writer_lock);
            g_writer_cv.wait(lock, [] { return !g_jobs.empty(); });
            job = std::move(g_jobs.front());
            g_jobs.pop_front();
        }
        PerfScope zone(PerfZone::CaptureWork);
        try {
            if (job.type == JobType::Start) {
                g_w = WriterCapture{};
                g_w.dir = job.rec->dir;
                fs::create_directories(g_w.dir / "images");
                fs::create_directories(g_w.dir / "sampled");
                if (job.rec->request.deep) fs::create_directories(g_w.dir / "draws");
                g_w.flip = job.rec->flip;
                g_w.probe_u = job.rec->request.probe_u >= 0 ? std::clamp(job.rec->request.probe_u, 0.0, 0.999999) : 0.5;
                g_w.probe_v = job.rec->request.probe_v >= 0 ? std::clamp(job.rec->request.probe_v, 0.0, 0.999999) : 0.5;
                spool = std::make_unique<CaptureSpool>(g_w.dir);
            } else if (error.empty() && job.type == JobType::Finish) {
                const u8* data = spool->map(job.rec->spool_size);
                const u32* stats = job.rec->slots_used ? reinterpret_cast<const u32*>(data + job.rec->stats_offset) : nullptr;
                size_t done = 0;
                auto next_update = Clock::now();
                for (Job& saved : job.rec->snapshots) {
                    if (Clock::now() >= next_update) {
                        set_status(std::format("writing capture ({} of {} snapshots)", done, job.rec->snapshots.size()));
                        next_update = Clock::now() + std::chrono::milliseconds(250);
                    }
                    ++done;
                    if (saved.bytes) saved.data = data + saved.file_offset;
                    switch (saved.type) {
                        case JobType::Baseline: writer_baseline(saved, true); break;
                        case JobType::Undefined: writer_baseline(saved, false); break;
                        case JobType::Final: writer_final(saved); break;
                        case JobType::Owner: writer_owner(saved); break;
                        case JobType::After: writer_deep(saved, stats); break;
                        case JobType::Presented: writer_presented(saved); break;
                        case JobType::Sampled: writer_sampled(saved); break;
                        case JobType::Uniform: writer_uniform(saved, job.rec->commands.at(saved.command - 1)); break;
                        default: break;
                    }
                }
                write_finish(*job.rec, stats);
            } else if (error.empty() && job.type == JobType::Page) {
                const auto& page = *job.page;
                vmaInvalidateAllocation(vk().vma, page.buffer.allocation, 0, page.used);
                for (const auto& span : page.spans)
                    spool->write(span.file, static_cast<const u8*>(page.buffer.mapped) + span.source, span.bytes);
            }
        } catch (const std::exception& e) {
            error = e.what();
        }
        if (job.page) {
            job.page->busy.store(false, std::memory_order_release);
            job.page->busy.notify_one();
        }
        if (job.type == JobType::Finish) {
            if (job.rec->stats_pool) vkDestroyQueryPool(vk().device, job.rec->stats_pool, nullptr);
            if (job.rec->time_pool) vkDestroyQueryPool(vk().device, job.rec->time_pool, nullptr);
            if (!error.empty()) set_status(std::format("capture failed: {}", error), 30);
            error.clear();
            spool.reset();
            g_w = WriterCapture{};
            job.rec.reset();
            g_phase = Phase::Idle;
        }
    }
}

void start_writer() {
    std::lock_guard lock(g_writer_lock);
    if (g_writer_started) return;
    g_writer_started = true;
    std::thread(writer_loop).detach();
}

// ---- recording ----------------------------------------------------------------------------------------------------------------------------

void host_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 host{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    host.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    host.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    // Readback also reads the source image. Order subsequent GPU writes after that transfer.
    host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &host;
    vkCmdPipelineBarrier2(cb, &dep);
}

VkPipeline g_diff_pipeline = VK_NULL_HANDLE;
VkPipelineLayout g_diff_layout = VK_NULL_HANDLE;

void ensure_diff_pipeline() {
    if (g_diff_pipeline) return;
    const VkContext& v = vk();
    VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_info.codeSize = sizeof kDiffSpirv;
    module_info.pCode = kDiffSpirv;
    VkShaderModule module;
    vk_check(vkCreateShaderModule(v.device, &module_info, nullptr, &module), "vkCreateShaderModule (capture diff)");
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DiffPush)};
    VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &range;
    vk_check(vkCreatePipelineLayout(v.device, &layout_info, nullptr, &g_diff_layout), "vkCreatePipelineLayout (capture diff)");
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr};
    info.layout = g_diff_layout;
    vk_check(vkCreateComputePipelines(v.device, VK_NULL_HANDLE, 1, &info, nullptr, &g_diff_pipeline), "vkCreateComputePipelines (capture diff)");
    vkDestroyShaderModule(v.device, module, nullptr);
}

// One subresource region of an image into a buffer: rows of `row_length` texels (0: the region's width) from `offset`; a 3D level's slices follow one another.
void copy_image_to_buffer(VkCommandBuffer cb, VkImage image, const ImageInfo& info, const Region& rg, VkBuffer buffer, u64 offset, u32 row_length) {
    VkBufferImageCopy2 copy{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
    copy.bufferOffset = offset;
    copy.bufferRowLength = row_length;
    copy.bufferImageHeight = row_length ? info.height : 0;
    copy.imageSubresource = {info.aspect, info.key.level, info.key.layer, 1};
    copy.imageOffset = {static_cast<s32>(rg.x), static_cast<s32>(rg.y), 0};
    copy.imageExtent = {rg.w, rg.h, info.slices};
    VkCopyImageToBufferInfo2 copy_info{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2};
    copy_info.srcImage = image;
    copy_info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    copy_info.dstBuffer = buffer;
    copy_info.regionCount = 1;
    copy_info.pRegions = &copy;
    vkCmdCopyImageToBuffer2(cb, &copy_info);
}

// A page retires at the submission which filled it. The last callback enqueues
// Finish only after every queue has delivered its pages to the writer.
void capture_completed(const std::shared_ptr<Recording>& rec) {
    if (rec->pending_pages.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        Job finish;
        finish.type = JobType::Finish;
        finish.rec = rec;
        push_job(std::move(finish));
    }
}

void seal_page(VkQueueData& q) {
    if (!g_rec || g_rec->page_queue != &q) return;
    Recording& rec = *g_rec;
    host_barrier(q.cb);
    Job job;
    job.type = JobType::Page;
    job.page = rec.pages[rec.next_page];
    rec.pending_pages.fetch_add(1, std::memory_order_relaxed);
    vk_queue_after_ordered(q, q.open_value, [job = std::move(job), capture = g_rec]() mutable {
        push_job(std::move(job));
        capture_completed(capture);
    });
    rec.page = nullptr;
    rec.page_queue = nullptr;
    rec.next_page = (rec.next_page + 1) % rec.pages.size();
}

struct PageRange { VkBuffer buffer; u64 offset; u32 rows; };

PageRange reserve_rows(VkQueueData& q, u64 file, u64 row_bytes, u32 rows, u64 alignment) {
    Recording& rec = *g_rec;
    if (rec.page_queue && rec.page_queue != &q) vk_queue_flush(*rec.page_queue);
    const auto aligned = [&](u64 used) { return (used + alignment - 1) / alignment * alignment; };
    if (rec.page && aligned(rec.page->used) + row_bytes > rec.page->buffer.size) seal_page(q);
    if (!rec.page) {
        auto& page = rec.pages[rec.next_page];
        if (!page) {
            page = std::make_shared<ReadbackPage>();
            page->buffer = vk_create_buffer(rec.readback_limit / rec.pages.size(), VkBufferKind::CaptureReadback);
        }
        if (page->busy.load(std::memory_order_acquire)) {
            vk_queue_flush(q);
            page->busy.wait(true, std::memory_order_acquire);
        }
        page->used = 0;
        page->spans.clear();
        page->busy.store(true, std::memory_order_relaxed);
        rec.page = page.get();
        rec.page_queue = &q;
    }
    ReadbackPage& p = *rec.page;
    const u64 off = aligned(p.used);
    rows = static_cast<u32>(std::min<u64>(rows, (p.buffer.size - off) / row_bytes));
    if (!rows) fail("capture row of {} bytes exceeds the readback page", row_bytes);
    const u64 length = rows * row_bytes;
    if (!p.spans.empty() && p.spans.back().source + p.spans.back().bytes == off && p.spans.back().file + p.spans.back().bytes == file)
        p.spans.back().bytes += length;
    else p.spans.push_back({off, file, length});
    p.used = off + length;
    return {p.buffer.buffer, off, rows};
}

template<class Copy>
void readback_rows(VkQueueData& q, Job job, u64 row_bytes, u32 rows, u32 slices, u32 alignment, Copy copy) {
    if (!row_bytes || !rows || !slices) return;
    Recording& rec = *g_rec;
    job.bytes = row_bytes * rows * slices;
    job.file_offset = (rec.spool_size + 3) & ~u64{3};
    rec.spool_size = job.file_offset + job.bytes;
    rec.readback_bytes += job.bytes;
    if (job.type == JobType::Stats) rec.stats_offset = job.file_offset;
    else rec.snapshots.push_back(job);
    vk_barrier_all(vk_queue_cb(q));
    u64 file = job.file_offset;
    for (u32 z = 0; z < slices; ++z) {
        for (u32 y = 0; y < rows;) {
            const PageRange range = reserve_rows(q, file, row_bytes, rows - y, alignment);
            copy(vk_queue_cb(q), range, z, y);
            file += range.rows * row_bytes;
            y += range.rows;
        }
    }
    host_barrier(vk_queue_cb(q));
}

void record_buffer_readback(VkQueueData& q, VkBuffer source, u64 bytes, Job job) {
    readback_rows(q, std::move(job), 4, static_cast<u32>((bytes + 3) / 4), 1, 4,
                  [&](VkCommandBuffer cb, PageRange dst, u32, u32 y) {
        const VkBufferCopy region{u64{y} * 4, dst.offset, u64{dst.rows} * 4};
        vkCmdCopyBuffer(cb, source, dst.buffer, 1, &region);
    });
}

// The window's crop in its texture's image. The crop is the game's (NVN texels); the image is `scale` times larger (internal resolution).
Region crop_region(const VkImageRec& img, const u32* crop) {
    const u32 x = std::min(img.scale.pixels(crop[0]), img.width), y = std::min(img.scale.pixels(crop[1]), img.height);
    return {x, y, std::min(crop[2] ? img.scale.span(crop[0], crop[2]) : img.width, img.width - x), std::min(crop[3] ? img.scale.span(crop[1], crop[3]) : img.height, img.height - y)};
}

ImageInfo info_of(NvnTexture& t, const VkViewInfo& view) {
    VkImageRec& img = vk_texture_image(t);
    ImageInfo info;
    info.key.texture = t.id;
    info.key.level = std::min(view.base_level, img.levels - 1);
    info.key.layer = img.type == VK_IMAGE_TYPE_3D ? 0 : std::min(view.base_layer, img.layers - 1);
    info.nvn_format = view.format ? view.format : t.format;
    info.format = img.format;
    info.width = std::max(img.width >> info.key.level, 1u);
    info.height = std::max(img.height >> info.key.level, 1u);
    info.slices = img.type == VK_IMAGE_TYPE_3D ? std::max(img.depth >> info.key.level, 1u) : 1;
    info.texture_width = t.width;
    info.texture_height = t.height;
    info.texture_depth = t.depth;
    info.levels = img.levels;
    info.layers = img.layers;
    info.target = t.target;
    info.scale = img.scale.factor();
    info.aspect = img.info.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : img.info.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    texel::Desc desc;
    if (img.samples != VK_SAMPLE_COUNT_1_BIT) info.why_not = "multisampled: not read back";
    else if (img.info.compressed) info.why_not = "block-compressed: not read back";
    else if (info.aspect == VK_IMAGE_ASPECT_STENCIL_BIT) info.bpt = 1;
    else if (texel::describe(img.format, desc)) info.bpt = desc.bytes;
    else info.why_not = std::format("the format {} is not read back", texel::format_name(img.format));
    info.tracked = info.bpt != 0;
    constexpr u32 kDisplay = 1;  // NVNtextureFlags: a window's texture
    if ((t.flags & kDisplay) && info.key.level == 0 && g_rec) info.picture = crop_region(img, g_rec->crop.data());
    return info;
}

// Copies `rg` of the image (all slices of a 3D level) into a read-back buffer; the job goes to the writer once the GPU is past it.
void record_readback(VkQueueData& q, NvnTexture& t, const ImageInfo& info, Region rg, Job job) {
    VkImageRec& img = vk_texture_image(t);
    gpu_use_note(img.use, q, vk_queue_open_value(q));
    job.info = info;
    job.region = info.slices > 1 ? Region{0, 0, info.width, info.rows()} : rg;
    readback_rows(q, std::move(job), u64{rg.w} * info.bpt, rg.h, info.slices, std::lcm(4u, info.bpt),
                  [&](VkCommandBuffer cb, PageRange dst, u32 z, u32 y) {
        VkBufferImageCopy2 copy{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
        copy.bufferOffset = dst.offset;
        copy.imageSubresource = {info.aspect, info.key.level, info.key.layer, 1};
        copy.imageOffset = {static_cast<s32>(rg.x), static_cast<s32>(rg.y + y), static_cast<s32>(z)};
        copy.imageExtent = {rg.w, dst.rows, 1};
        VkCopyImageToBufferInfo2 ci{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2};
        ci.srcImage = img.image;
        ci.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ci.dstBuffer = dst.buffer;
        ci.regionCount = 1;
        ci.pRegions = &copy;
        vkCmdCopyImageToBuffer2(cb, &ci);
    });
    gpu_use_note(img.use, q, q.open_value);
}

Region full_region(const ImageInfo& info) { return {0, 0, info.width, info.height}; }

Region intersect(Region a, s64 x0, s64 y0, s64 x1, s64 y1) {
    const s64 ax1 = s64{a.x} + a.w, ay1 = s64{a.y} + a.h;
    const s64 nx0 = std::max<s64>(a.x, x0), ny0 = std::max<s64>(a.y, y0), nx1 = std::min(ax1, x1), ny1 = std::min(ay1, y1);
    if (nx1 <= nx0 || ny1 <= ny0) return {0, 0, 0, 0};
    return {static_cast<u32>(nx0), static_cast<u32>(ny0), static_cast<u32>(nx1 - nx0), static_cast<u32>(ny1 - ny0)};
}

// Notes that the current command writes `rg` of the texture's view; the first write of an image in the frame reads it whole first (what the frame started from).
void note_write(VkQueueData& q, NvnTexture& t, const VkViewInfo& view, const Region* limit) {
    Recording& rec = *g_rec;
    if (rec.current < 0) return;
    const ImageInfo info = info_of(t, view);
    rec.images.emplace(info.key, info);
    CommandRec& cmd = rec.commands[static_cast<size_t>(rec.current)];
    for (const Write& w : cmd.writes)
        if (w.key == info.key) return;  // already noted for this command
    if (!info.tracked) {
        cmd.writes.push_back({info.key, {}, &t});
        return;
    }
    Region rg = full_region(info);
    // Subword depth and stencil copies require a four-byte-aligned buffer offset.
    if (limit && info.slices == 1 && (info.aspect == VK_IMAGE_ASPECT_COLOR_BIT || info.bpt % 4 == 0))
        rg = intersect(rg, limit->x, limit->y, s64{limit->x} + limit->w, s64{limit->y} + limit->h);
    cmd.writes.push_back({info.key, rg, &t});
    if (rec.baselined.insert(info.key).second) {
        VkImageRec& img = vk_texture_image(t);
        vk_end_rendering(q);
        // the GPU's copies of the image (what the frame started from) and of its owners (none yet)
        GpuImage& g = rec.gpu[info.key];
        g.info = info;
        const u64 texels = u64{info.width} * info.rows();
        g.shadow = vk_create_buffer((texels * info.bpt + 3) & ~u64{3}, VkBufferKind::DeviceScratch);
        g.owner = vk_create_buffer(texels * 4, VkBufferKind::DeviceScratch);
        if (info.slices == 1) {
            const double u = rec.request.probe_u >= 0 ? std::clamp(rec.request.probe_u, 0.0, 0.999999) : 0.5, v = rec.request.probe_v >= 0 ? std::clamp(rec.request.probe_v, 0.0, 0.999999) : 0.5;
            std::tie(g.probe_x, g.probe_y) = probe_texel(info, u, v, rec.flip);
        }
        VkCommandBuffer cb = vk_queue_cb(q);
        gpu_use_note(img.use, q, q.open_value);
        vk_barrier_all(cb);
        vkCmdFillBuffer(cb, g.owner.buffer, 0, VK_WHOLE_SIZE, 0);
        Job job;
        if (img.initialized) {
            copy_image_to_buffer(cb, img.image, info, full_region(info), g.shadow.buffer, 0, 0);
            vk_barrier_all(cb);
            g.initial_pending = true;
        } else {
            vkCmdFillBuffer(cb, g.shadow.buffer, 0, VK_WHOLE_SIZE, 0);
            vk_barrier_all(cb);
            job.type = JobType::Undefined;
            job.info = info;
            rec.snapshots.push_back(std::move(job));
        }
    }
}

// The diff of one command's region of one image (capture_diff.comp), then the region into the image's shadow.
void diff_write(VkQueueData& q, Recording& rec, Write& w, u32 command) {
    GpuImage& g = rec.gpu[w.key];
    const ImageInfo& info = g.info;
    VkImageRec& img = vk_texture_image(*w.texture);
    const u32 rows = w.region.h * info.slices;
    const u64 bytes = u64{w.region.w} * rows * info.bpt;
    VkCommandBuffer cb = vk_queue_cb(q);
    gpu_use_note(img.use, q, q.open_value);
    if (rec.scratch.size < bytes) {  // the scratch grows; the old one goes once the work that uses it is done
        if (rec.scratch.buffer) {
            VkOwnedBuffer old = rec.scratch;
            vk_queue_after(q, q.open_value, [old]() mutable { vk_destroy_buffer(old); });
        }
        rec.scratch = vk_create_buffer(std::max<u64>((bytes + 3) & ~u64{3}, 16u << 20), VkBufferKind::DeviceScratch);
    }
    vk_barrier_all(cb);
    copy_image_to_buffer(cb, img.image, info, w.region, rec.scratch.buffer, 0, 0);
    vk_barrier_all(cb);
    if (!rec.stats.buffer) {
        rec.stats = vk_create_buffer(u64{kSlots} * kSlotWords * 4, VkBufferKind::DeviceScratch);
        vkCmdFillBuffer(cb, rec.stats.buffer, 0, VK_WHOLE_SIZE, 0);
        vk_barrier_all(cb);
    }
    if (rec.slots_used < kSlots) {
        w.slot = static_cast<s32>(rec.slots_used++);
        DiffPush push{};
        push.current = rec.scratch.address;
        push.shadow = g.shadow.address;
        push.owner = g.owner.address;
        push.stats = rec.stats.address + u64{static_cast<u32>(w.slot)} * kSlotWords * 4;
        push.rx = w.region.x;
        push.ry = info.slices > 1 ? 0 : w.region.y;
        push.rw = w.region.w;
        push.rh = rows;
        push.width = info.width;
        push.bpt = info.bpt;
        push.command = command;
        switch (info.format) {
            case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R32G32B32_SFLOAT: case VK_FORMAT_R32G32B32A32_SFLOAT: case VK_FORMAT_D32_SFLOAT: push.nan_mode = 1; break;
            case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R16G16B16_SFLOAT: case VK_FORMAT_R16G16B16A16_SFLOAT: push.nan_mode = 2; break;
            case VK_FORMAT_B10G11R11_UFLOAT_PACK32: push.nan_mode = 3; break;
            default: push.nan_mode = 0;
        }
        push.probe_x = g.probe_x;
        push.probe_y = g.probe_y;
        push.mask = info.format == VK_FORMAT_D24_UNORM_S8_UINT || info.format == VK_FORMAT_X8_D24_UNORM_PACK32 ? 0x00FFFFFFu : ~0u;  // a depth copy's top byte is undefined
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_diff_pipeline);
        vkCmdPushConstants(cb, g_diff_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
        vk_draw_foreign_push();  // the draws push theirs again (vk_draw.h)
        VkDiagCommand note{};
        note.kind = "capture diff";
        note.queue = q.index;
        note.a = command;
        note.b = static_cast<u32>(w.key.texture);
        vk_diag_mark(cb, note);
        vkCmdDispatch(cb, (w.region.w + 15) / 16, (rows + 15) / 16, 1);
        vk_barrier_all(cb);
    } else {
        ++rec.slots_dropped;
    }
    if (info.bpt % 4 || w.slot < 0) {
        copy_image_to_buffer(cb, img.image, info, w.region, g.shadow.buffer, (u64{info.slices > 1 ? 0 : w.region.y} * info.width + w.region.x) * info.bpt, info.width);
        vk_barrier_all(cb);
    }
    rec.diffed_bytes += bytes;
    rec.batch_diff_bytes += bytes;
}

// The texture at the end of the frame: level 0 (layer 0, slice 0) as a read-back; formats the CPU does not decode go through a blit into RGBA8 (or RGBA16F).
void record_sampled(VkQueueData& q, NvnTexture& t) {
    Recording& rec = *g_rec;
    VkImageRec& img = vk_texture_image(t);
    // (10240, not 4096: a 4x internal resolution makes the game's 1600 by 900 targets 6400 by 3600, and its 21:9 output, the window's images included, 10240 by 4320)
    if (!img.initialized || img.samples != VK_SAMPLE_COUNT_1_BIT || img.width > 10240 || img.height > 10240) {
        ++rec.sampled_skipped;
        return;
    }
    ImageInfo info;
    info.key.texture = t.id;
    info.nvn_format = t.format;
    info.format = img.format;
    info.width = img.width;
    info.height = img.height;
    info.slices = 1;
    info.texture_width = t.width;
    info.texture_height = t.height;
    info.texture_depth = t.depth;
    info.levels = img.levels;
    info.layers = img.layers;
    info.target = t.target;
    info.scale = img.scale.factor();
    info.aspect = img.info.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : img.info.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    Job job;
    job.type = JobType::Sampled;
    job.info = info;
    texel::Desc desc;
    VkCommandBuffer cb = vk_queue_cb(q);
    gpu_use_note(img.use, q, q.open_value);
    VkImage temp_image = VK_NULL_HANDLE;
    VmaAllocation temp_allocation = nullptr;
    VkImage source = img.image;
    u64 bytes = 0;
    if (img.info.compressed && texel::bc_format(img.format)) {
        bytes = u64{(img.width + 3) / 4} * ((img.height + 3) / 4) * img.info.bytes;
    } else if (!img.info.compressed && (info.aspect == VK_IMAGE_ASPECT_STENCIL_BIT || texel::describe(img.format, desc))) {
        bytes = u64{img.width} * img.height * (info.aspect == VK_IMAGE_ASPECT_STENCIL_BIT ? 1 : desc.bytes);
    } else {
        // a blit into an image the CPU decodes
        const bool hdr = img.format == VK_FORMAT_BC6H_UFLOAT_BLOCK || img.format == VK_FORMAT_BC6H_SFLOAT_BLOCK;
        const VkFormat to = hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : img.info.srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
        VkFormatProperties props{};
        vkGetPhysicalDeviceFormatProperties(vk().physical, img.format, &props);
        if (!(props.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) || info.aspect != VK_IMAGE_ASPECT_COLOR_BIT) {
            ++rec.sampled_skipped;
            return;
        }
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = to;
        ci.extent = {img.width, img.height, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VmaAllocationCreateInfo ai{};
        ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (vmaCreateImage(vk().vma, &ci, &ai, &temp_image, &temp_allocation, nullptr) != VK_SUCCESS) {
            ++rec.sampled_skipped;
            return;
        }
        VkImageMemoryBarrier2 to_general{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        to_general.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        to_general.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        to_general.dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
        to_general.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        to_general.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        to_general.srcQueueFamilyIndex = to_general.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_general.image = temp_image;
        to_general.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &to_general;
        vkCmdPipelineBarrier2(cb, &dep);
        vk_barrier_all(cb);
        VkImageBlit2 blit{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {static_cast<s32>(img.width), static_cast<s32>(img.height), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1] = {static_cast<s32>(img.width), static_cast<s32>(img.height), 1};
        VkBlitImageInfo2 bi{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
        bi.srcImage = img.image;
        bi.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        bi.dstImage = temp_image;
        bi.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        bi.regionCount = 1;
        bi.pRegions = &blit;
        bi.filter = VK_FILTER_NEAREST;
        vkCmdBlitImage2(cb, &bi);
        source = temp_image;
        job.decoded_format = to;
        info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        bytes = u64{img.width} * img.height * (hdr ? 8 : 4);
    }
    const u32 block_height = img.info.compressed && source == img.image ? 4u : 1u;
    const u32 rows = (img.height + block_height - 1) / block_height;
    const u32 byte_alignment = block_height == 4 ? img.info.bytes : job.decoded_format != VK_FORMAT_UNDEFINED ?
                               (job.decoded_format == VK_FORMAT_R16G16B16A16_SFLOAT ? 8u : 4u) : static_cast<u32>(bytes / (u64{img.width} * rows));
    readback_rows(q, std::move(job), bytes / rows, rows, 1, std::lcm(4u, byte_alignment),
                  [&](VkCommandBuffer copy_cb, PageRange dst, u32, u32 y) {
        VkBufferImageCopy2 copy{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
        copy.bufferOffset = dst.offset;
        copy.imageSubresource = {info.aspect, 0, 0, 1};
        copy.imageOffset.y = static_cast<s32>(y * block_height);
        copy.imageExtent = {img.width, std::min(dst.rows * block_height, img.height - y * block_height), 1};
        VkCopyImageToBufferInfo2 ci{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2};
        ci.srcImage = source;
        ci.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ci.dstBuffer = dst.buffer;
        ci.regionCount = 1;
        ci.pRegions = &copy;
        vkCmdCopyImageToBuffer2(copy_cb, &ci);
    });
    gpu_use_note(img.use, q, q.open_value);
    if (temp_image) vk_queue_after(q, q.open_value, [temp_image, temp_allocation] { vmaDestroyImage(vk().vma, temp_image, temp_allocation); });
    ++rec.sampled_written;
}

void start_recording(VkQueueData& q, u64 frame, const u32* crop) {
    auto rec = std::make_shared<Recording>();
    {
        std::lock_guard lock(g_lock);
        rec->request = g_request;
    }
    rec->frame = frame + 1;
    if (crop) std::copy_n(crop, 4, rec->crop.begin());
    rec->started = Clock::now();
    // Reserve at most a quarter of the remaining host budget for the four transfer pages.
    // Leave room for command metadata, encoding and the game's own allocations.
    if (auto available = nvn_options().host_memory_available) {
        rec->readback_limit = std::min<u64>(rec->readback_limit, available() / 4);
        if (rec->readback_limit < (4ull << 20)) {
            set_status("capture skipped: less than 16 MiB of host memory left", 8);
            g_phase = Phase::Idle;
            return;
        }
    }
    rec->dir = rec->request.root / capture_folder_name("frame", rec->frame);
    rec->flip = vk_origin_lower_left();
    rec->started_at = local_time_text();
    // the GPU diff: its pipeline and the slots of its results (texels changed 0, box from ~0 down and from 0 up)
    const VkContext& v = vk();
    if (v.host_query_reset) {
        if (v.pipeline_statistics) {
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
            info.queryCount = kStatsQueries;
            info.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT | VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
                                      VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT | VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
                                      VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT | VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT |
                                      VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
            if (vkCreateQueryPool(v.device, &info, nullptr, &rec->stats_pool) == VK_SUCCESS) vkResetQueryPool(v.device, rec->stats_pool, 0, kStatsQueries);
        }
        if (v.timestamp_bits) {
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = kTimeQueries;
            if (vkCreateQueryPool(v.device, &info, nullptr, &rec->time_pool) == VK_SUCCESS) vkResetQueryPool(v.device, rec->time_pool, 0, kTimeQueries);
        }
    }
    // the pass the frame starts in: the targets set before its first command
    PassRec pass;
    const RecordState& r = *q.record;
    for (const Target& t : r.colors) pass.colors.push_back(t.texture ? ImageKey{t.texture->id, t.view.base_level, t.view.base_layer} : ImageKey{});
    if (r.depth.texture) {
        pass.has_depth = true;
        pass.depth = {r.depth.texture->id, r.depth.view.base_level, r.depth.view.base_layer};
    }
    rec->passes.push_back(pass);
    start_writer();
    Job start;
    start.type = JobType::Start;
    start.rec = rec;
    push_job(std::move(start));
    g_rec = rec;
    g_phase = Phase::Recording;
    set_status("recording");
}

void end_recording(Context& c, VkQueueData& q, NvnWindow& window, u32 index, const u32* crop) {
    Recording& rec = *g_rec;
    vk_end_rendering(q);
    // the written images as the frame left them, and which command last changed each texel
    for (auto& [key, g] : rec.gpu) {
        Job final_job;
        final_job.type = JobType::Final;
        final_job.info = g.info;
        record_buffer_readback(q, g.shadow.buffer, u64{g.info.width} * g.info.rows() * g.info.bpt, final_job);
        Job owner_job;
        owner_job.type = JobType::Owner;
        owner_job.info = g.info;
        record_buffer_readback(q, g.owner.buffer, u64{g.info.width} * g.info.rows() * 4, owner_job);
        vk_queue_after(q, q.open_value, [shadow = g.shadow, owner = g.owner]() mutable {
            vk_destroy_buffer(shadow);
            vk_destroy_buffer(owner);
        });
    }
    // the presented picture
    if (NvnTexture* texture = window.textures[index]) {
        vk_texture_prepare(c, q, *texture, VkTexUse::Source, false);
        VkImageRec& img = vk_texture_image(*texture);
        rec.window_key = {texture->id, 0, 0};
        rec.window_known = true;
        const Region picture = crop_region(img, crop);
        for (Job& job : rec.snapshots)
            if (job.info.key == rec.window_key && (job.info.picture.x != picture.x || job.info.picture.y != picture.y || job.info.picture.w != picture.w || job.info.picture.h != picture.h)) {
                job.info.picture = picture;  // the crop of the frame's own present: a capture of the first frame started without one
                job.info.probe_history = false;
            }
        texel::Desc desc;
        if (texel::describe(img.format, desc) && desc.bytes == 4 && img.samples == VK_SAMPLE_COUNT_1_BIT) {
            ImageInfo info;
            info.key = rec.window_key;
            info.format = img.format;
            info.width = img.width;
            info.height = img.height;
            info.scale = img.scale.factor();
            info.bpt = 4;
            info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
            Job job;
            job.type = JobType::Presented;
            record_readback(q, *texture, info, picture, job);
        }
    }
    // the textures the frame sampled and did not write
    std::set<u64> written;
    for (const auto& [key, info] : rec.images) written.insert(key.texture);
    u32 count = 0;
    for (const auto& [id, pointer] : rec.sampled) {
        if (written.count(id)) continue;
        if (++count > 300) {
            ++rec.sampled_skipped;
            continue;
        }
        // A sampled texture can be finalized before present. Hold it until its last copy has a timeline value.
        const auto hold = nvn_texture_hold();
        if (nvn_texture_is_live_held(pointer) && pointer->id == id) {
            record_sampled(q, *pointer);
        } else {
            ++rec.sampled_skipped;
        }
    }
    if (rec.slots_used) {
        Job stats;
        stats.type = JobType::Stats;
        record_buffer_readback(q, rec.stats.buffer, u64{rec.slots_used} * kSlotWords * 4, std::move(stats));
    }
    const u64 value = vk_queue_flush(q);
    vk_queue_after(q, value, [stats = rec.stats, scratch = rec.scratch]() mutable {
        vk_destroy_buffer(stats);
        vk_destroy_buffer(scratch);
    });
    auto capture = g_rec;
    rec.frame_ms = std::chrono::duration<double, std::milli>(Clock::now() - rec.started).count();
    g_rec.reset();
    g_phase = Phase::Writing;
    set_status("writing");
    vk_queue_after_ordered(q, value, [capture] { capture_completed(capture); });
}

// ---- the end: capture.json, summary.txt -------------------------------------------------------------------------------------------------

const char* const kStatNames[kStatValues] = {"vertices", "primitives", "vertex_invocations", "clipping_invocations", "primitives_after_clipping", "fragment_invocations", "compute_invocations"};

std::string value_text(const std::array<float, 4>& v, u32 channels) {
    std::string out = "(";
    for (u32 c = 0; c < std::max(channels, 1u) && c < 4; ++c) out += std::format("{}{:.4g}", c ? ", " : "", v[c]);
    return out + ")";
}

struct Anomaly {
    int severity = 3;  // 1 serious, 2 likely a problem, 3 worth knowing
    std::string kind, text;
    u32 command = 0;
};

void write_finish(Recording& rec, const u32* words) {
    const VkContext& v = vk();
    // the queries (every command buffer of the frame has completed)
    std::vector<u64> stats(u64{rec.stats_used} * kStatValues, 0), times(rec.time_used, 0);
    if (rec.stats_pool && rec.stats_used)
        vkGetQueryPoolResults(v.device, rec.stats_pool, 0, rec.stats_used, stats.size() * sizeof(u64), stats.data(), kStatValues * sizeof(u64), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (rec.time_pool && rec.time_used) vkGetQueryPoolResults(v.device, rec.time_pool, 0, rec.time_used, times.size() * sizeof(u64), times.data(), sizeof(u64), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    const u64 mask = v.timestamp_bits >= 64 ? ~u64{0} : (u64{1} << v.timestamp_bits) - 1;
    auto gpu_us = [&](const CommandRec& c) -> double {
        if (c.time_query < 0) return -1;
        const u64 a = times[static_cast<size_t>(c.time_query)] & mask, b = times[static_cast<size_t>(c.time_query) + 1] & mask;
        return static_cast<double>((b - a) & mask) * v.timestamp_period / 1000.0;
    };
    // what each command changed in each image: the GPU diff's slots, in command order
    if (words) {
        for (const CommandRec& c : rec.commands)
            for (const Write& w : c.writes) {
                if (w.slot < 0) continue;
                const u32* st = words + u64{static_cast<u32>(w.slot)} * kSlotWords;
                CmdResult r;
                r.key = w.key;
                r.read = true;
                r.changed = st[0];
                r.nan_introduced = st[5];
                if (r.changed) {
                    r.x0 = ~st[1];
                    r.y0 = ~st[2];
                    r.x1 = st[3];
                    r.y1 = st[4];
                }
                g_w.results[c.index].push_back(r);
                const auto it = g_w.images.find(w.key);
                if (it == g_w.images.end() || !r.changed) continue;
                ImageState& s = it->second;
                s.changed_total += r.changed;
                s.writers.push_back(c.index);
                s.last_command = c.index;
                if (r.nan_introduced && !s.first_nan_command) s.first_nan_command = c.index;
                if (st[6] && s.decodable && s.info.bpt <= 16) {  // the probe's new bytes
                    u8 bytes[16];
                    std::memcpy(bytes, st + 7, 16);
                    ProbeStep p;
                    p.command = c.index;
                    texel::decode_one(s.info.format, s.desc, bytes, p.value.data());
                    s.probe.push_back(p);
                }
            }
    }
    // Image files are already on disk. Only command metadata and probe values remain.
    for (auto& [key, s] : g_w.images) {
        std::set<u32> distinct(s.writers.begin(), s.writers.end());
        s.output.distinct_writers = static_cast<u32>(distinct.size());
    }
    // per command: what it changed
    std::map<u32, u64> changed_by;
    for (const auto& [cmd, list] : g_w.results)
        for (const CmdResult& r : list) changed_by[cmd] += r.changed;
    std::map<u64, std::vector<u32>> writers_of_texture;  // texture id -> commands that changed it
    for (const auto& [cmd, list] : g_w.results)
        for (const CmdResult& r : list)
            if (r.changed) writers_of_texture[r.key.texture].push_back(cmd);
    // problems
    std::vector<Anomaly> anomalies;
    for (const auto& [key, s] : g_w.images) {
        const ImageOut& o = s.output;
        if (o.nan)
            anomalies.push_back({1, "nan", std::format("{} holds {} NaN channel values at the end of the frame; the first command that wrote a NaN was #{}", o.name, o.nan, s.first_nan_command), s.first_nan_command});
        if (o.inf) anomalies.push_back({2, "infinity", std::format("{} holds {} infinite channel values at the end of the frame", o.name, o.inf), s.last_command});
    }
    std::set<u64> feedback_seen, early_seen;  // one report per texture
    for (const CommandRec& c : rec.commands) {
        const bool draw = c.type == FcCommand::Draw;
        for (size_t k = 0; k < c.sampled.size(); ++k) {
            const u64 t = c.sampled[k];
            const auto [first_level, level_count] = k < c.sampled_levels.size() ? c.sampled_levels[k] : std::pair<u32, u32>{0, 1};
            for (const Write& w : c.writes) {  // the same texture and a level the view covers (a mip chain that reads level n and writes n + 1 is not a loop)
                if (w.key.texture != t || w.key.level < first_level || w.key.level >= first_level + level_count || !feedback_seen.insert(t).second) continue;
                // a view of that level alone is a loop; a view of several levels is usually a mip chain that reads one level and writes the next (worth knowing only)
                anomalies.push_back({level_count == 1 ? 2 : 3, "feedback",
                                     level_count == 1 ? std::format("command #{} ({}) samples level {} of texture {} while it can write that level (a feedback loop: undefined on the GPU unless no texel it writes is read)", c.index, c.kind, w.key.level, t)
                                                      : std::format("command #{} ({}) samples texture {} through a view of levels {} to {} while it writes level {} (a mip chain reads another level; a loop if it reads that one)", c.index, c.kind, t, first_level, first_level + level_count - 1, w.key.level),
                                     c.index});
            }
            const auto it = writers_of_texture.find(t);
            if (it != writers_of_texture.end() && !it->second.empty() && it->second.front() > c.index && early_seen.insert(t).second)
                anomalies.push_back({3, "read_before_write", std::format("command #{} ({}) samples texture {} before the frame's first write to it (#{}): it reads what an earlier frame left", c.index, c.kind, t, it->second.front()), c.index});
        }
        // (the stencil plane is not read back: a draw that can write it and had something to rasterize may have changed that alone, and is marked in the list of commands instead)
        const u64* counted = c.stats_query >= 0 ? &stats[static_cast<size_t>(c.stats_query) * kStatValues] : nullptr;
        const bool stencil_unknown = c.stencil && !(counted && counted[1] > 0 && counted[4] == 0);
        if (draw && changed_by[c.index] == 0 && !stencil_unknown) {
            bool all_read = !c.writes.empty();
            for (const Write& w : c.writes) {
                const auto img = rec.images.find(w.key);
                all_read = all_read && img != rec.images.end() && img->second.tracked && w.region.w && w.region.h;
            }
            std::string why;
            if (c.writes.empty()) why = "it writes no target (every channel is masked and depth writes are off)";
            else if (!all_read) why = "its region is empty (scissor or viewport) or its targets are not read back";
            else if (c.stats_query >= 0) {
                const u64* st = &stats[static_cast<size_t>(c.stats_query) * kStatValues];
                if (st[1] > 0 && st[4] == 0) why = std::format("all {} primitives were clipped or culled before rasterization (positions outside the view volume, or degenerate)", st[1]);
                else if (st[5] == 0) why = std::format("{} primitives reached the rasterizer and no fragment was shaded (face culling, the scissor, or the early depth or stencil test)", st[4]);
                else why = std::format("{} fragments were shaded and no texel changed (blending, the channel mask, a late depth test, discard, or the same values again)", st[5]);
            } else {
                why = "no texel changed";
            }
            anomalies.push_back({3, "no_effect", std::format("draw #{}: {}", c.index, why), c.index});
        }
    }
    for (const SampledOut& s : g_w.sampled)
        if (s.all_zero)
            anomalies.push_back({u64{s.info.width} * s.info.height <= 16 ? 3 : 2, "zero_texture",
                                 std::format("texture {} ({} {}x{}) is sampled and every byte of its level 0 is zero: never uploaded or never drawn?", s.texture, texel::format_name(s.info.format), s.info.width, s.info.height), 0});
    std::stable_sort(anomalies.begin(), anomalies.end(), [](const Anomaly& a, const Anomaly& b) { return a.severity < b.severity; });

    // the probe: its history in each image and the chain of commands that made it
    struct ChainStep {
        ImageKey key;
        u32 x = 0, y = 0;  // picture coordinates of the image
        u32 owner = 0;
        std::array<float, 4> value{};
        u32 assumed = 0;  // the texel was unchanged: the owner is the last command that covers it (it may have written the same value)
    };
    std::vector<ChainStep> chain;
    std::string chain_end;
    if (rec.window_known && g_w.images.count(rec.window_key)) {
        ImageKey key = rec.window_key;
        std::set<ImageKey> seen;
        for (int depth = 0; depth < 10; ++depth) {
            const auto it = g_w.images.find(key);
            if (it == g_w.images.end() || !seen.insert(key).second) break;
            const ImageState& s = it->second;
            const u32 x = s.probe_x, my = s.probe_y;
            const u32 py = g_w.flip ? s.info.height - 1 - my : my;
            ChainStep step{key, x, py, s.probe_owner, s.probe_final};
            if (step.owner == 0 || step.owner > rec.commands.size()) {
                // Unchanged in this frame. The last command whose region covers the texel and that shaded fragments may have written the value it already held (a static picture
                // redrawn the same): the chain goes on through it, marked as assumed.
                for (const CommandRec& c : rec.commands)
                    for (const Write& w : c.writes) {
                        if (w.key != key || x < w.region.x || x >= w.region.x + w.region.w || my < w.region.y || my >= w.region.y + w.region.h) continue;
                        const bool shaded = c.stats_query < 0 || c.type != FcCommand::Draw || stats[static_cast<size_t>(c.stats_query) * kStatValues + 5] > 0;
                        if (shaded) step.assumed = c.index;
                    }
                if (!step.assumed) {
                    chain.push_back(step);
                    chain_end = "the texel was not changed in this frame and no command's region covers it: it holds what an earlier frame or the start of the frame left";
                    break;
                }
                step.owner = step.assumed;
            }
            chain.push_back(step);
            const CommandRec& c = rec.commands[step.owner - 1];
            // the next image: one the owner sampled that the frame wrote before it, closest in aspect ratio to this one
            const ImageKey* next = nullptr;
            double best = 1e9;
            for (const u64 t : c.sampled)
                for (const auto& [k, other] : g_w.images) {
                    if (k == key || k.texture != t || k.level != 0 || other.writers.empty() || other.writers.front() >= c.index) continue;  // not the image itself (a draw that samples its own target)
                    const double ratio = std::fabs(std::log((static_cast<double>(other.info.width) / other.info.height) / (static_cast<double>(s.info.width) / s.info.height)));
                    if (ratio < best) {
                        best = ratio;
                        next = &k;
                    }
                }
            if (!next) {
                const bool self = std::find(c.sampled.begin(), c.sampled.end(), key.texture) != c.sampled.end();
                chain_end = self ? std::format("its owner samples the image it draws into ({}): the value it read is that image's own earlier contents (a feedback loop; see the problems)", s.output.name)
                            : c.type == FcCommand::CopyToTexture ? std::format("its owner is a {}: the value is the copy's source (an upload from memory the CPU or a decoder wrote, or another texture)", c.kind)
                            : c.type == FcCommand::ClearTexture || c.type == FcCommand::ClearColor || c.type == FcCommand::ClearDepthStencil ? std::format("its owner is a {}: the value is the clear value", c.kind)
                            : c.sampled.empty() ? "its owner samples no texture: the value comes from the shaders, the vertices and the uniform buffers"
                                                : "its owner samples no image this frame wrote before it: its inputs are textures from outside the frame, its uniform buffers and vertices";
                break;
            }
            key = *next;
        }
    }

    // capture.json
    JsonWriter j;
    j.begin_object().field("format", "ttyd frame capture 1").field("present", rec.frame).field("started_at", rec.started_at).field("trigger", rec.request.trigger);
    j.field("recording_ms", std::chrono::duration<double, std::milli>(Clock::now() - rec.started).count()).field("readback_bytes", rec.readback_bytes);
    j.field("frame_recording_ms", rec.frame_ms).field("gpu_diffed_bytes", rec.diffed_bytes).field("diff_slots", rec.slots_used).field("diff_slots_dropped", rec.slots_dropped);
    j.field("readback_budget_bytes", rec.readback_limit);
    {
        u64 dumps = 0;
        for (const auto& [command, list] : g_w.uniforms) dumps += list.size();
        j.key("uniform_heads").begin_object().field("read", rec.uniform_reads).field("without_buffer", rec.uniform_unread).field("written", dumps).end_object();
    }
    j.field("orientation", "every image is stored top row first, as the picture shows it; memory row 0 is the bottom of the picture (NVN's default lower-left window origin) when flipped is true");
    j.field("ownership", "a texel's owner is the last command that changed its value in this frame; a command that writes the value a texel already holds leaves no mark (owner 0: unchanged)");
    j.field("flipped", g_w.flip);
    j.key("context").begin_array();
    {
        size_t at = 0;
        const std::string& text = rec.request.context;
        while (at < text.size()) {
            const size_t end = text.find('\n', at);
            j.value(text.substr(at, end == std::string::npos ? std::string::npos : end - at));
            if (end == std::string::npos) break;
            at = end + 1;
        }
    }
    j.end_array();
    j.key("device").begin_object().field("name", v.properties.deviceName).field("pipeline_statistics", rec.stats_pool != VK_NULL_HANDLE).field("timestamps", rec.time_pool != VK_NULL_HANDLE).end_object();
    if (!g_w.presented_png.empty()) j.key("presented").begin_object().field("png", g_w.presented_png).field("width", g_w.presented_w).field("height", g_w.presented_h).field("window_texture", rec.window_key.texture).end_object();
    j.key("probe").begin_object().field("u", g_w.probe_u).field("v", g_w.probe_v);
    if (g_w.presented_w) j.field("picture_x", static_cast<u32>(g_w.probe_u * g_w.presented_w)).field("picture_y", static_cast<u32>(g_w.probe_v * g_w.presented_h));
    j.field("source", rec.request.probe_u >= 0 ? "the mouse when the capture was asked for" : "the centre of the picture");
    j.key("chain").begin_array();
    for (const ChainStep& s : chain) {
        const ImageState& st = g_w.images[s.key];
        j.begin_object().field("image", st.output.name).field("x", s.x).field("y", s.y).field("value", value_text(s.value, st.desc.channels)).field("owner", s.owner);
        if (s.assumed) j.field("owner_assumed", true);
        if (s.owner && s.owner <= rec.commands.size()) j.field("owner_kind", rec.commands[s.owner - 1].kind);
        j.end_object();
    }
    j.end_array().field("chain_ends", chain_end);
    j.key("histories").begin_array();
    for (const auto& [key, s] : g_w.images) {
        if (!s.probe_in || s.probe.empty()) continue;
        j.begin_object().field("image", s.output.name).field("x", s.probe_x).field("y", g_w.flip ? s.info.height - 1 - s.probe_y : s.probe_y);
        j.field("initial", s.initial_defined ? value_text(s.probe_initial, s.desc.channels) : std::string("undefined"));
        j.key("steps").begin_array();
        for (const ProbeStep& p : s.probe) j.begin_object().field("command", p.command).field("value", value_text(p.value, s.desc.channels)).end_object();
        j.end_array().end_object();
    }
    j.end_array().end_object();
    j.key("problems").begin_array();
    for (const Anomaly& a : anomalies) j.begin_object().field("severity", a.severity).field("kind", a.kind).field("command", a.command).field("text", a.text).end_object();
    j.end_array();
    j.key("passes").begin_array();
    for (size_t p = 0; p < rec.passes.size(); ++p) {
        const PassRec& pass = rec.passes[p];
        j.begin_object().field("index", static_cast<u64>(p)).field("first_command", pass.first_command);
        j.key("colors").begin_array();
        for (const ImageKey& k : pass.colors) j.value(k.texture ? std::format("t{} level {} layer {}", k.texture, k.level, k.layer) : std::string("none"));
        j.end_array();
        if (pass.has_depth) j.field("depth", std::format("t{} level {} layer {}", pass.depth.texture, pass.depth.level, pass.depth.layer));
        j.end_object();
    }
    j.end_array();
    j.key("commands").begin_array();
    for (const CommandRec& c : rec.commands) {
        j.begin_object().field("index", c.index).field("kind", c.kind).field("pass", c.pass);
        const double us = gpu_us(c);
        if (us >= 0) j.field("gpu_us", us);
        if (c.stats_query >= 0) {
            const u64* st = &stats[static_cast<size_t>(c.stats_query) * kStatValues];
            j.key("statistics").begin_object();
            for (u32 i = 0; i < kStatValues; ++i) j.field(kStatNames[i], st[i]);
            j.end_object();
        }
        j.field("texels_changed", changed_by[c.index]);
        if (c.stencil) j.field("stencil", "the draw can write the stencil plane, which is not read back: texels_changed does not count it");
        j.key("writes").begin_array();
        const auto results = g_w.results.find(c.index);
        for (const Write& w : c.writes) {
            const auto img = rec.images.find(w.key);
            j.begin_object().field("image", img != rec.images.end() ? image_name(img->second) : std::format("t{}", w.key.texture));
            if (img != rec.images.end() && !img->second.tracked) {
                j.field("not_read_back", img->second.why_not);
            } else {
                const u32 h = img != rec.images.end() ? img->second.height : 0;
                j.key("region").begin_array().value(w.region.x).value(g_w.flip && h ? h - w.region.y - w.region.h : w.region.y).value(w.region.w).value(w.region.h).end_array();
            }
            if (results != g_w.results.end() && img != rec.images.end())
                for (const CmdResult& r : results->second) {
                    if (r.key != w.key) continue;
                    j.field("texels_changed", r.changed);
                    if (r.changed) {
                        const u32 h = img->second.height;
                        const u32 top = g_w.flip ? h - 1 - r.y1 : r.y0, bottom = g_w.flip ? h - 1 - r.y0 : r.y1;
                        j.key("changed_box").begin_array().value(r.x0).value(top).value(r.x1).value(bottom).end_array();
                    }
                    if (r.nan_introduced) j.field("nan_written", r.nan_introduced);
                }
            j.end_object();
        }
        j.end_array();
        if (!c.sampled.empty()) {
            j.key("samples_textures").begin_array();
            for (const u64 t : c.sampled) j.value(t);
            j.end_array();
        }
        if (!c.detail.empty()) j.key("state").json(c.detail);
        if (const auto u = g_w.uniforms.find(c.index); u != g_w.uniforms.end()) {
            j.key("uniform_buffers").begin_array();
            for (const UniformDump& d : u->second) {
                j.begin_object().field("binding", d.label).field("address", std::format("0x{:x}", d.address)).field("size", d.size).key("words").begin_array();
                for (const u32 w : d.words) {
                    const float f = std::bit_cast<float>(w);
                    j.value(std::isfinite(f) && std::fabs(f) > 1e-30f && std::fabs(f) < 1e30f ? std::format("{:08x}={:.6g}", w, f) : std::format("{:08x}", w));
                }
                j.end_array().end_object();
            }
            j.end_array();
        }
        j.end_object();
    }
    j.end_array();
    j.key("images").begin_array();
    for (const auto& [key, s] : g_w.images) {
        const ImageOut& o = s.output;
        j.begin_object().field("name", o.name).field("texture", key.texture).field("level", key.level).field("layer", key.layer).field("nvn_format", s.info.nvn_format).field("format", texel::format_name(s.info.format));
        j.field("vk_format", static_cast<u32>(s.info.format));
        j.field("width", s.info.width).field("height", s.info.height).field("slices", s.info.slices).field("bytes_per_texel", s.info.bpt);
        j.field("texture_size", std::format("{}x{}x{}, {} levels, {} layers, NVN target {}", s.info.texture_width, s.info.texture_height, s.info.texture_depth, s.info.levels, s.info.layers, s.info.target));
        j.field("scale", s.info.scale);  // the internal-resolution factor: width and height above are the image's, texture_size the NVN texture's
        j.field("initial", s.initial_defined ? "read before the frame's first write" : "undefined (the image had no contents before this frame)");
        if (!o.initial_png.empty()) j.field("initial_png", o.initial_png);
        if (!o.png.empty()) j.field("png", o.png);
        j.field("raw_png", o.raw_png).field("owner_png", o.owner_png).field("owner_raw_png", o.owner_raw_png);
        j.field("texels_changed", s.changed_total).field("commands_that_changed_it", o.distinct_writers);
        if (s.decodable) {
            j.key("channels").begin_array();
            for (u32 c = 0; c < std::max(s.desc.channels, 1u) && c < 4; ++c) j.begin_object().field("min", o.min[c]).field("max", o.max[c]).field("mean", o.mean[c]).end_object();
            j.end_array().field("nan", o.nan).field("inf", o.inf);
        }
        if (rec.window_known && key == rec.window_key) j.field("presented", true);
        if (const Region& p = s.info.picture; p.w && p.h)  // where the picture lies in the image (top row first, like the image)
            j.key("picture").begin_array().value(p.x).value(g_w.flip ? s.info.height - p.y - p.h : p.y).value(p.w).value(p.h).end_array();
        j.end_object();
    }
    for (const auto& [key, info] : rec.images)
        if (!info.tracked) j.begin_object().field("name", image_name(info)).field("texture", key.texture).field("not_read_back", info.why_not).end_object();
    j.end_array();
    j.key("sampled").begin_array();
    for (const SampledOut& s : g_w.sampled) {
        j.begin_object().field("texture", s.texture).field("format", texel::format_name(s.info.format)).field("nvn_format", s.info.nvn_format).field("width", s.info.width).field("height", s.info.height);
        j.field("texture_size", std::format("{}x{}x{}, {} levels, {} layers, NVN target {}", s.info.texture_width, s.info.texture_height, s.info.texture_depth, s.info.levels, s.info.layers, s.info.target));
        j.field("scale", s.info.scale);  // the internal-resolution factor: width and height above are the image's, texture_size the NVN texture's
        if (!s.png.empty()) j.field("png", s.png);
        if (!s.problem.empty()) j.field("problem", s.problem);
        if (s.all_zero) j.field("all_zero", true);
        if (s.uniform) j.field("one_value", true);
        j.end_object();
    }
    j.end_array().field("sampled_not_read", rec.sampled_skipped);
    j.end_object();
    write_text(g_w.dir / "capture.json", j.text());

    // summary.txt
    std::string t;
    t += std::format("Frame capture of present {} ({}), {}\n", rec.frame, rec.started_at, rec.request.trigger);
    t += rec.request.context.empty() ? std::string() : rec.request.context + (rec.request.context.back() == '\n' ? "" : "\n");
    t += std::format("{} commands in {} passes; {} images written, {} other textures sampled. Picture: frame.png ({}x{}).\n", rec.commands.size(), rec.passes.size(), g_w.images.size(), g_w.sampled.size(), g_w.presented_w, g_w.presented_h);
    t += "Images are top row first; boxes are x0,y0-x1,y1 in picture orientation. A texel's owner is the last command that changed it (a rewrite of the same value leaves no mark).\n";
    t += "ttyd-tool frame --pixel x,y traces any pixel; --command n prints one command whole.\n\n";
    t += "PROBLEMS (1 serious, 2 likely, 3 worth knowing)\n";
    if (anomalies.empty()) t += "  none found\n";
    {  // the serious and likely ones in full, the rest grouped by kind with a few examples (all of them are in capture.json)
        u32 printed = 0;
        std::map<std::string, std::vector<const Anomaly*>> minor;
        for (const Anomaly& a : anomalies) {
            if (a.severity >= 3) minor[a.kind].push_back(&a);
            else if (printed++ < 40) t += std::format("  [{}] {}\n", a.severity, a.text);
        }
        if (printed > 40) t += std::format("  ... {} more of severity 1 and 2 in capture.json\n", printed - 40);
        for (const auto& [kind, list] : minor) {
            t += std::format("  [3] {} x{}:", kind, list.size());
            for (size_t i = 0; i < list.size() && i < 3; ++i) t += std::format("{} {}", i ? ";" : "", list[i]->text);
            if (list.size() > 3) t += "; ...";
            t += "\n";
        }
    }
    t += std::format("\nPROBE ({:.3f}, {:.3f}) of the picture = pixel {}, {} ({})\n", g_w.probe_u, g_w.probe_v, static_cast<u32>(g_w.probe_u * g_w.presented_w), static_cast<u32>(g_w.probe_v * g_w.presented_h),
                     rec.request.probe_u >= 0 ? "under the mouse" : "the centre");
    for (const ChainStep& s : chain) {
        const ImageState& st = g_w.images[s.key];
        t += std::format("  {} at {},{} = {} <- ", st.output.name, s.x, s.y, value_text(s.value, st.desc.channels));
        if (s.owner && s.owner <= rec.commands.size()) {
            const CommandRec& c = rec.commands[s.owner - 1];
            t += std::format("#{} {}{}", c.index, c.kind, s.assumed ? " (assumed: unchanged this frame, the last command covering it)" : "");
            if (!c.sampled.empty()) {
                t += ", samples";
                for (const u64 id : c.sampled) t += std::format(" t{}", id);
            }
            t += "\n";
        } else {
            t += "unchanged this frame\n";
        }
    }
    if (!chain_end.empty()) t += "  (" + chain_end + ")\n";
    for (const auto& [key, s] : g_w.images) {
        if (!s.probe_in || s.probe.empty() || s.probe.size() > 64) continue;
        t += std::format("  history in {}: {}", s.output.name, s.initial_defined ? value_text(s.probe_initial, s.desc.channels) : std::string("undefined"));
        for (const ProbeStep& p : s.probe) t += std::format(" -#{}-> {}", p.command, value_text(p.value, s.desc.channels));
        t += "\n";
    }
    t += "\nCOMMANDS\n";
    u32 last_pass = ~0u;
    for (const CommandRec& c : rec.commands) {
        if (c.pass != last_pass) {
            last_pass = c.pass;
            const PassRec& pass = rec.passes[c.pass];
            t += std::format(" pass {}:", c.pass);
            for (const ImageKey& k : pass.colors)
                if (k.texture) t += std::format(" color t{}", k.texture);
            if (pass.has_depth) t += std::format(" depth t{}", pass.depth.texture);
            t += "\n";
        }
        if (c.type == FcCommand::Update) continue;
        t += std::format("  #{:<4} {:<26}", c.index, c.kind);
        if (const double us = gpu_us(c); us >= 0) t += std::format(" {:7.1f} us", us);
        if (c.stats_query >= 0) {
            const u64* st = &stats[static_cast<size_t>(c.stats_query) * kStatValues];
            if (c.type == FcCommand::Dispatch) t += std::format("  invocations {}", st[6]);
            else t += std::format("  prims {}->{} frags {}", st[1], st[4], st[5]);
        }
        const auto results = g_w.results.find(c.index);
        for (const Write& w : c.writes) {
            const auto img = rec.images.find(w.key);
            u64 changed = 0;
            if (results != g_w.results.end())
                for (const CmdResult& r : results->second)
                    if (r.key == w.key) changed += r.changed;
            t += std::format("  -> t{} {}", w.key.texture, img != rec.images.end() && !img->second.tracked ? std::string("(not read)") : std::format("{} texels", changed));
        }
        if (c.stencil) t += " (and stencil, not read)";
        if (!c.sampled.empty()) {
            t += "  reads";
            for (size_t i = 0; i < c.sampled.size() && i < 6; ++i) t += std::format(" t{}", c.sampled[i]);
            if (c.sampled.size() > 6) t += " ...";
        }
        t += "\n";
    }
    t += "\nIMAGES WRITTEN\n";
    for (const auto& [key, s] : g_w.images) {
        const ImageOut& o = s.output;
        t += std::format("  {:<44} {} texels changed by {} commands{}{}\n", o.name, s.changed_total, o.distinct_writers, o.nan ? std::format(", {} NaN", o.nan) : "", rec.window_known && key == rec.window_key ? "  (presented)" : "");
    }
    write_text(g_w.dir / "summary.txt", t);
    {
        std::lock_guard lock(g_lock);
        g_bundles.push_back(display(g_w.dir));
        g_completed_present.store(rec.frame, std::memory_order_release);
    }
    set_status(std::format("saved {}", display(g_w.dir)), 8);
    std::println(stderr, "frame capture: present {} written to {} ({} commands, {} images, {} problems)", rec.frame, display(g_w.dir), rec.commands.size(), g_w.images.size(), anomalies.size());
}

}  // namespace

// ---- the interface ------------------------------------------------------------------------------------------------------------------------

void vk_framecap_init() { ensure_diff_pipeline(); }

bool vk_framecap_request(const FrameCaptureRequest& request, std::string& why) {
    if (!vk_ready()) {
        why = "the GPU is not running yet";
        return false;
    }
    {
        std::lock_guard lock(g_lock);
        const Phase phase = g_phase.load();
        if (phase != Phase::Idle) {
            why = phase == Phase::Writing ? "the last capture is still being written" : "a capture is already under way";
            return false;
        }
        g_request = request;
        g_phase.store(Phase::Armed, std::memory_order_release);
    }
    set_status("waiting for the frame");
    return true;
}

std::string vk_framecap_status() {
    std::lock_guard lock(g_lock);
    if (g_status_until != Clock::time_point{} && Clock::now() > g_status_until) g_status.clear();
    return g_status;
}

bool vk_framecap_busy() {
    const Phase phase = g_phase.load(std::memory_order_acquire);
    return phase == Phase::Recording || phase == Phase::Writing;
}
bool vk_framecap_recording() { return g_phase.load(std::memory_order_relaxed) == Phase::Recording; }
bool vk_framecap_vertex_heads() { return g_rec && g_rec->request.vertices; }

u64 vk_framecap_completed_present() { return g_completed_present.load(std::memory_order_acquire); }

void vk_framecap_submitting(VkQueueData& q) { seal_page(q); }

void vk_framecap_first_submit(VkQueueData& q) {
    if (g_phase.load(std::memory_order_acquire) != Phase::Armed) return;
    {
        std::lock_guard lock(g_lock);
        if (g_request.present != 1) return;
    }
    start_recording(q, 0, nullptr);
}

void vk_framecap_present(Context& c, VkQueueData& q, NvnWindow& window, u32 index, u64 frame, const u32* crop) {
    const Phase phase = g_phase.load(std::memory_order_acquire);
    if (phase == Phase::Recording && g_rec && frame >= g_rec->frame) {
        end_recording(c, q, window, index, crop);
        return;
    }
    if (phase != Phase::Armed) return;
    u64 wanted;
    {
        std::lock_guard lock(g_lock);
        wanted = g_request.present;
    }
    if (wanted == 0 || frame + 1 >= wanted) start_recording(q, frame, crop);
}

void vk_framecap_command_begin(VkQueueData& q, FcCommand kind, const char* name, u32 color_index) {
    if (!g_rec) return;
    Recording& rec = *g_rec;
    CommandRec cmd;
    cmd.index = static_cast<u32>(rec.commands.size()) + 1;
    cmd.kind = name;
    cmd.type = kind;
    cmd.pass = static_cast<u32>(rec.passes.size()) - 1;
    rec.commands.push_back(std::move(cmd));
    rec.current = static_cast<s32>(rec.commands.size()) - 1;
    RecordState& r = *q.record;
    if (kind == FcCommand::Draw || kind == FcCommand::ClearColor || kind == FcCommand::ClearDepthStencil) {
        const DrawState& d = r.draw;
        // the region the command can change: the scissor and the viewport (widened by a few texels), or a clear's rectangle
        Region limit{0, 0, 1u << 30, 1u << 30};
        // the game's scissor and viewport are in its own texels; the images are `scale` times larger with the internal-resolution enhancement (all the targets of a scope share one scale)
        RenderScale scale;
        for (const Target& t : r.colors)
            if (t.texture) {
                scale = vk_texture_image(*t.texture).scale;
                break;
            }
        if (!scale.scaled() && r.depth.texture) scale = vk_texture_image(*r.depth.texture).scale;
        if (kind == FcCommand::Draw) {
            const s32* sc = d.scissor[0];
            limit = intersect(limit, scale.edge(sc[0]), scale.edge(sc[1]), scale.edge(s64{sc[0]} + sc[2]), scale.edge(s64{sc[1]} + sc[3]));
            if (d.viewport_count <= 1 && d.viewport[0][2] > 0 && d.viewport[0][3] > 0) {
                const float* vp = d.viewport[0];
                const float k = scale.factor();
                limit = intersect(limit, static_cast<s64>(std::floor(vp[0] * k)) - 4, static_cast<s64>(std::floor(vp[1] * k)) - 4, static_cast<s64>(std::ceil((vp[0] + vp[2]) * k)) + 4, static_cast<s64>(std::ceil((vp[1] + vp[3]) * k)) + 4);
            }
        } else if (d.scissor_set) {  // (clear_rect, vk_queue.cpp)
            const s32* sc = d.scissor[0];
            limit = intersect(limit, scale.edge(sc[0]), scale.edge(sc[1]), scale.edge(s64{sc[0]} + sc[2]), scale.edge(s64{sc[1]} + sc[3]));
        }
        auto bits = [](u32 word, u32 low, u32 count) { return (word >> low) & ((1u << count) - 1u); };
        for (size_t i = 0; i < r.colors.size(); ++i) {
            if (!r.colors[i].texture) continue;
            if (kind == FcCommand::ClearDepthStencil) break;
            if (kind == FcCommand::ClearColor && i != color_index) continue;
            if (kind == FcCommand::Draw && bits(d.channel_mask, 4 * static_cast<u32>(i), 4) == 0) continue;
            note_write(q, *r.colors[i].texture, r.colors[i].view, &limit);
        }
        if (r.depth.texture) {
            const bool depth_writes = bits(d.depth_stencil[0], 0, 1) && bits(d.depth_stencil[0], 1, 1);
            const bool stencil_writes = bits(d.depth_stencil[0], 2, 1) && (d.stencil_write_mask[0] || d.stencil_write_mask[1]);
            if (kind == FcCommand::Draw && stencil_writes && vk_texture_image(*r.depth.texture).info.stencil) {
                const auto changes = [&](u32 face) { return d.stencil_write_mask[face] && bits(d.depth_stencil[1], face ? 20 : 4, 12) != 0x111; };  // an operation of the face that is not KEEP (1)
                rec.commands.back().stencil = changes(0) || changes(1);
            }
            if (kind == FcCommand::ClearDepthStencil || (kind == FcCommand::Draw && (depth_writes || stencil_writes))) note_write(q, *r.depth.texture, r.depth.view, &limit);
        }
    }
}

void vk_framecap_writes(VkQueueData& q, NvnTexture& texture, const VkViewInfo& view) {
    if (!g_rec) return;
    note_write(q, texture, view, nullptr);
}

void vk_framecap_detail(std::string json, std::vector<FcUniform> uniforms) {
    if (!g_rec || g_rec->current < 0) return;
    CommandRec& c = g_rec->commands[static_cast<size_t>(g_rec->current)];
    c.detail = std::move(json);
    c.uniforms = std::move(uniforms);
}

void vk_framecap_sampled(NvnTexture& texture, u32 base_level, u32 level_count) {
    if (!g_rec) return;
    g_rec->sampled.emplace(texture.id, &texture);
    if (g_rec->current < 0) return;
    CommandRec& c = g_rec->commands[static_cast<size_t>(g_rec->current)];
    const auto it = std::find(c.sampled.begin(), c.sampled.end(), texture.id);
    if (it == c.sampled.end()) {
        c.sampled.push_back(texture.id);
        c.sampled_levels.emplace_back(base_level, std::max(level_count, 1u));
    } else {  // the same texture through two views: the levels of both
        auto& [first, count] = c.sampled_levels[static_cast<size_t>(it - c.sampled.begin())];
        const u32 last = std::max(first + count, base_level + std::max(level_count, 1u));
        first = std::min(first, base_level);
        count = last - first;
    }
}

void vk_framecap_query_begin(VkCommandBuffer cb) {
    if (!g_rec || g_rec->current < 0) return;
    Recording& rec = *g_rec;
    CommandRec& c = rec.commands[static_cast<size_t>(rec.current)];
    if (rec.stats_pool && rec.stats_used < kStatsQueries) {
        c.stats_query = static_cast<s32>(rec.stats_used++);
        vkCmdBeginQuery(cb, rec.stats_pool, static_cast<u32>(c.stats_query), 0);
    }
    if (rec.time_pool && rec.time_used + 2 <= kTimeQueries) {
        c.time_query = static_cast<s32>(rec.time_used);
        rec.time_used += 2;
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, rec.time_pool, static_cast<u32>(c.time_query));
    }
}

void vk_framecap_query_end(VkCommandBuffer cb) {
    if (!g_rec || g_rec->current < 0) return;
    Recording& rec = *g_rec;
    const CommandRec& c = rec.commands[static_cast<size_t>(rec.current)];
    if (c.time_query >= 0) vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, rec.time_pool, static_cast<u32>(c.time_query) + 1);
    if (c.stats_query >= 0) vkCmdEndQuery(cb, rec.stats_pool, static_cast<u32>(c.stats_query));
}

void vk_framecap_command_end(VkQueueData& q) {
    if (!g_rec || g_rec->current < 0) return;
    Recording& rec = *g_rec;
    CommandRec& c = rec.commands[static_cast<size_t>(rec.current)];
    if (!c.writes.empty() || !c.uniforms.empty()) vk_end_rendering(q);
    for (Write& w : c.writes) {
        const auto info = rec.images.find(w.key);
        auto gpu = rec.gpu.find(w.key);
        if (info == rec.images.end() || gpu == rec.gpu.end() || !w.texture) continue;
        if (gpu->second.initial_pending) {
            Job initial;
            initial.type = JobType::Baseline;
            initial.info = info->second;
            record_buffer_readback(q, gpu->second.shadow.buffer, u64{initial.info.width} * initial.info.rows() * initial.info.bpt, initial);
            gpu->second.initial_pending = false;
        }
        if (!w.region.w || !w.region.h) continue;
        diff_write(q, rec, w, c.index);
        if (rec.request.deep && w.slot >= 0 && info->second.slices == 1) {  // Shift+F9: the region as this command left it, for a preview of what it changed
            Job job;
            job.type = JobType::After;
            job.command = c.index;
            job.slot = w.slot;
            record_readback(q, *w.texture, info->second, w.region, job);
        }
    }
    u32 head_bytes = 0;
    for (const FcUniform& u : c.uniforms) {
        const u32 n = static_cast<u32>(std::min<u64>(u.size, 256)) & ~3u;
        if (!u.buffer || !n) ++rec.uniform_unread;
        else { ++rec.uniform_reads; head_bytes += n; }
    }
    if (head_bytes) {
        Job job;
        job.type = JobType::Uniform;
        job.command = c.index;
        readback_rows(q, std::move(job), head_bytes, 1, 1, 4, [&](VkCommandBuffer cb, PageRange dst, u32, u32) {
            for (const FcUniform& u : c.uniforms) {
                const u64 n = std::min<u64>(u.size, 256) & ~u64{3};
                if (!u.buffer || !n) continue;
                const VkBufferCopy region{u.offset, dst.offset, n};
                gpu_use_note(*u.use, q, q.open_value);
                vkCmdCopyBuffer(cb, u.buffer, dst.buffer, 1, &region);
                dst.offset += n;
            }
        });
    }
    rec.current = -1;
    // Make timeline progress visible during frames with hundreds of full-screen comparisons.
    if (rec.batch_diff_bytes >= (128ull << 20)) {
        vk_queue_flush(q);
        rec.batch_diff_bytes = 0;
    }
}

void vk_framecap_targets_set(VkQueueData& q) {
    if (!g_rec) return;
    Recording& rec = *g_rec;
    PassRec pass;
    pass.first_command = static_cast<u32>(rec.commands.size()) + 1;
    const RecordState& r = *q.record;
    for (const Target& t : r.colors) pass.colors.push_back(t.texture ? ImageKey{t.texture->id, t.view.base_level, t.view.base_layer} : ImageKey{});
    if (r.depth.texture) {
        pass.has_depth = true;
        pass.depth = {r.depth.texture->id, r.depth.view.base_level, r.depth.view.base_layer};
    }
    // a pass with no command yet is replaced (the game sets targets several times in a row)
    if (!rec.passes.empty() && rec.passes.back().first_command == pass.first_command) rec.passes.back() = pass;
    else rec.passes.push_back(pass);
}

void vk_framecap_finish(double seconds) {
    const auto until = Clock::now() + std::chrono::milliseconds(static_cast<s64>(seconds * 1000));
    while (g_phase.load() == Phase::Writing && Clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(10));
}

void vk_framecap_report(JsonWriter& json) {
    std::lock_guard lock(g_lock);
    if (g_bundles.empty()) return;
    json.key("frame_captures").begin_array();
    for (const std::string& b : g_bundles) json.value(b);
    json.end_array();
}

}  // namespace ttyd
