#pragma once
// Screenshots: PNG files written on a thread of their own (DESIGN.txt section 8, step 4 M2), and stb_image to read them back.
//
// The game thread and the completion thread never encode: they hand over the pixels (RGB, what the display would scan out of a swap image with its
// alpha left out) and go on. The writer thread encodes with stb_image_write into data/local/runs/<run>/frames/frame-NNNNNN.png. vk_png_flush waits
// for the queue to empty (before the run report is written, which lists the files).

#include <functional>
#include <string>
#include <vector>

#include "common/bytes.h"
#include "common/file.h"
#include "common/json.h"

namespace ttyd {

struct VkShot {
    u64 frame = 0;
    u64 step = 0;
    u32 pass_index = 0;
    std::string path;
    u32 width = 0, height = 0;
    u64 file_bytes = 0;
    bool ok = false;
};

void vk_png_start(const fs::path& directory);
// Queues a screenshot of `frame`: width x height pixels of RGB, row by row from the top. The vector's memory is taken over.
void vk_png_submit(u64 frame, u64 step, u32 pass_index, u32 width, u32 height, std::vector<u8> rgb);
// Writes one file now on the calling thread (the self-test's).
bool vk_png_write(const fs::path& path, u32 width, u32 height, const std::vector<u8>& rgb);
void vk_png_flush();
std::vector<VkShot> vk_png_shots();
// Reads a PNG back as 8-bit RGB (the self-test's check of what was written).
bool vk_png_read(const fs::path& path, u32& width, u32& height, std::vector<u8>& rgb);
// Lossless images of any bytes (the frame capture's raw texels and ownership maps, vk_framecap.h): `channels` 8-bit channels per pixel (1 to 4), rows from the top, on the calling
// thread. `level` is the zlib effort (1 fast to 9 small). The reader gives the file's own channel count.
void vk_png_write_rows(const fs::path& path, u32 width, u32 height, u32 channels, int level, const std::function<void(u32, std::span<u8>)>& row);
bool vk_png_read_channels(const fs::path& path, u32& width, u32& height, u32& channels, std::vector<u8>& data);

}  // namespace ttyd
