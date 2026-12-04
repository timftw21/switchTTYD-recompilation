// The PNG writer thread (vk_png.h) and the stb implementations.

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_WINDOWS_UTF8
#define STBIW_WINDOWS_UTF8
#include <stb_image.h>
#include <stb_image_write.h>

#include "graphics/vk_png.h"
#include "diagnostics/perf.h"

#include <algorithm>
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

bool vk_png_write_channels(const fs::path& path, u32 width, u32 height, u32 channels, const u8* data, int level) {
    std::error_code ignored;
    fs::create_directories(path.parent_path(), ignored);
    std::lock_guard encoder(g_encoder_lock);
    stbi_write_png_compression_level = std::clamp(level, 0, 9);
    return stbi_write_png(display(path).c_str(), static_cast<int>(width), static_cast<int>(height), static_cast<int>(channels), data, static_cast<int>(width * channels)) != 0;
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
