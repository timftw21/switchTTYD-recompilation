// The PNG writer thread (vk_png.h) and the stb implementations.

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_WINDOWS_UTF8
#define STBIW_WINDOWS_UTF8
#include <stb_image.h>
#include <stb_image_write.h>

#define MINIZ_NO_ARCHIVE_APIS
#define MINIZ_NO_INFLATE_APIS
#define MINIZ_NO_ZLIB_COMPATIBLE_NAMES
#include <miniz.h>

#include "graphics/vk_png.h"
#include "diagnostics/perf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <format>
#include <mutex>
#include <thread>

namespace ttyd {

namespace {

struct Job {
    u64 frame, step;
    u32 pass_index, width, height;
    std::vector<u8> rgb;
};

std::mutex g_lock;
std::condition_variable g_wake, g_idle;
std::deque<Job> g_jobs;
std::vector<VkShot> g_shots;
fs::path g_directory;
bool g_busy = false;
std::thread g_writer;
bool g_started = false;

std::mutex g_encoder_lock;  // stb_image_write's compression level is a global: one encode at a time sets and uses it

bool write_file(const fs::path& path, u32 width, u32 height, const std::vector<u8>& rgb) {
    std::error_code ignored;
    fs::create_directories(path.parent_path(), ignored);
    std::lock_guard encoder(g_encoder_lock);
    stbi_write_png_compression_level = 8;
    return stbi_write_png(display(path).c_str(), static_cast<int>(width), static_cast<int>(height), 3, rgb.data(), static_cast<int>(width) * 3) != 0;
}

void writer_loop() {
    perf_thread_register("png writer");
    for (;;) {
        Job job;
        {
            std::unique_lock lock(g_lock);
            g_busy = false;
            g_idle.notify_all();
            g_wake.wait(lock, [] { return !g_jobs.empty(); });
            job = std::move(g_jobs.front());
            g_jobs.pop_front();
            g_busy = true;
        }
        VkShot shot;
        shot.frame = job.frame;
        shot.step = job.step;
        shot.pass_index = job.pass_index;
        shot.width = job.width;
        shot.height = job.height;
        const fs::path path = g_directory / std::format("frame-{:06}.png", job.frame);
        shot.path = display(path);
        shot.ok = write_file(path, job.width, job.height, job.rgb);
        std::error_code error;
        if (shot.ok) shot.file_bytes = fs::file_size(path, error);
        std::lock_guard lock(g_lock);
        g_shots.push_back(std::move(shot));
    }
}

}  // namespace

void vk_png_start(const fs::path& directory) {
    std::lock_guard lock(g_lock);
    g_directory = directory;
    if (g_started) return;
    g_started = true;
    g_writer = std::thread(writer_loop);
    g_writer.detach();  // ends with the process
}

void vk_png_submit(u64 frame, u64 step, u32 pass_index, u32 width, u32 height, std::vector<u8> rgb) {
    {
        std::lock_guard lock(g_lock);
        g_jobs.push_back({frame, step, pass_index, width, height, std::move(rgb)});
    }
    g_wake.notify_one();
}

bool vk_png_write(const fs::path& path, u32 width, u32 height, const std::vector<u8>& rgb) { return write_file(path, width, height, rgb); }

void vk_png_flush() {
    std::unique_lock lock(g_lock);
    if (!g_started) return;
    g_idle.wait_for(lock, std::chrono::seconds(30), [] { return g_jobs.empty() && !g_busy; });
}

std::vector<VkShot> vk_png_shots() {
    std::lock_guard lock(g_lock);
    std::vector<VkShot> out = g_shots;
    std::sort(out.begin(), out.end(), [](const VkShot& a, const VkShot& b) { return a.frame < b.frame; });
    return out;
}

void vk_png_write_rows(const fs::path& path, u32 width, u32 height, u32 channels, int level, const std::function<void(u32, std::span<u8>)>& row) {
    if (!width || !height || channels < 1 || channels > 4 || u64{width} * channels >= UINT32_MAX) fail("invalid PNG dimensions");
    OutputFile file(path);
    const auto word = [](u32 n) -> std::array<u8, 4> { return {u8(n >> 24), u8(n >> 16), u8(n >> 8), u8(n)}; };
    const auto chunk = [&](const char* name, std::span<const u8> bytes) {
        const std::span type(reinterpret_cast<const u8*>(name), 4);
        file.write(word(static_cast<u32>(bytes.size())));
        file.write(type);
        file.write(bytes);
        auto crc = mz_crc32(0, type.data(), type.size());
        if (!bytes.empty()) crc = mz_crc32(crc, bytes.data(), bytes.size());
        file.write(word(static_cast<u32>(crc)));
    };
    file.write(std::array<u8, 8>{137, 80, 78, 71, 13, 10, 26, 10});
    constexpr u8 colour[] = {0, 0, 4, 2, 6};
    std::array<u8, 13> header{};
    std::ranges::copy(word(width), header.begin());
    std::ranges::copy(word(height), header.begin() + 4);
    header[8] = 8;
    header[9] = colour[channels];
    chunk("IHDR", header);

    mz_stream stream{};
    if (mz_deflateInit(&stream, level) != MZ_OK) fail("cannot initialize PNG compressor");
    const std::unique_ptr<mz_stream, decltype(&mz_deflateEnd)> cleanup(&stream, mz_deflateEnd);
    std::array<u8, 64 * 1024> compressed;
    std::vector<u8> scan(1 + size_t{width} * channels);
    stream.next_out = compressed.data();
    stream.avail_out = static_cast<unsigned>(compressed.size());
    for (u32 y = 0; y < height; ++y) {
        auto pixels = std::span(scan).subspan(1);
        row(y, pixels);
        scan[0] = 1;  // PNG Sub filter, encoded in-place from right to left
        for (size_t i = pixels.size(); i-- > channels;) pixels[i] -= pixels[i - channels];
        stream.next_in = scan.data();
        stream.avail_in = static_cast<unsigned>(scan.size());
        const bool last = y + 1 == height;
        do {
            const int rc = mz_deflate(&stream, last ? MZ_FINISH : MZ_NO_FLUSH);
            if (rc != MZ_OK && rc != MZ_STREAM_END) fail("PNG compression failed ({})", rc);
            if (!stream.avail_out || rc == MZ_STREAM_END) {
                const size_t n = compressed.size() - stream.avail_out;
                if (n) chunk("IDAT", std::span(compressed).first(n));
                stream.next_out = compressed.data();
                stream.avail_out = static_cast<unsigned>(compressed.size());
            }
            if (rc == MZ_STREAM_END) break;
        } while (stream.avail_in || last);
    }
    chunk("IEND", {});
    file.close();
}

bool vk_png_read_channels(const fs::path& path, u32& width, u32& height, u32& channels, std::vector<u8>& data) {
    int w = 0, h = 0, n = 0;
    unsigned char* pixels = stbi_load(display(path).c_str(), &w, &h, &n, 0);
    if (!pixels) return false;
    width = static_cast<u32>(w);
    height = static_cast<u32>(h);
    channels = static_cast<u32>(n);
    data.assign(pixels, pixels + static_cast<size_t>(w) * h * n);
    stbi_image_free(pixels);
    return true;
}

bool vk_png_read(const fs::path& path, u32& width, u32& height, std::vector<u8>& rgb) {
    int w = 0, h = 0, channels = 0;
    unsigned char* data = stbi_load(display(path).c_str(), &w, &h, &channels, 3);
    if (!data) return false;
    width = static_cast<u32>(w);
    height = static_cast<u32>(h);
    rgb.assign(data, data + static_cast<size_t>(w) * h * 3);
    stbi_image_free(data);
    return true;
}

}  // namespace ttyd
