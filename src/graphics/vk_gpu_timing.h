#pragma once
// GPU time of the game's commands for the performance capture (diagnostics/perf.h; DESIGN.txt section 7).
//
// While it is on, every draw, dispatch, clear, copy and buffer update the back end records is bracketed by two timestamps (vkCmdWriteTimestamp2, all commands) in a ring of queries.
// The completion thread reads them once the command buffer is done, resets them on the host (hostQueryReset) and adds them up by frame (the present the command's work belongs to),
// by program (the vertex and pixel stages, or the compute stage) and by kind. Every command is fenced by full memory barriers already (vk_queue.h), so the intervals are close to
// each command's own time on the GPU, including the uploads and barriers it needed.
//
// Off (the default) it costs one relaxed load per command. It needs timestamps on the queue family and host query reset; without them it stays off and says so.

#include <string>
#include <vector>

#include "common/json.h"
#include "graphics/vk_queue.h"

namespace ttyd {

struct ShaderRow;

bool vk_gpu_timing_supported(std::string* why = nullptr);
// Turns the timing on or off (any thread; the next command sees it). Turning it on clears the sums.
void vk_gpu_timing_enable(bool on);
bool vk_gpu_timing_on();
// Around one command on the recording thread: the slot of the first timestamp (~0u when off or the ring is full), then the second timestamp and what the command was.
u32 vk_gpu_timing_begin(VkQueueData& queue);
void vk_gpu_timing_end(VkQueueData& queue, u32 slot, const char* kind, const ShaderRow* first, const ShaderRow* second);
// The present (vk_present): the commands recorded after it belong to the next frame.
void vk_gpu_timing_present(u64 frame);
// Every command that was timed has been read (the capture's analysis waits for it).
bool vk_gpu_timing_settled();

struct VkGpuFrameTime {
    u64 frame = 0;           // the present that shows the work
    u32 commands = 0;
    double busy_ms = 0;      // the sum of the commands' intervals
    double span_ms = 0;      // from the first command's start to the last one's end
};
std::vector<VkGpuFrameTime> vk_gpu_timing_frames();
// Programs and kinds by GPU time, the slowest single commands, and the ring's counts (timed, dropped for a full ring).
void vk_gpu_timing_report(JsonWriter& json, u32 frames, u32 top);
// The programs, slowest first: "vs=<hash12> ps=<hash12>" with the total and per-frame milliseconds (for summary.txt).
struct VkGpuProgramTime {
    std::string program;
    const char* kind = "";
    u64 count = 0;
    double total_ms = 0, max_us = 0;
};
std::vector<VkGpuProgramTime> vk_gpu_timing_programs();

// ---- the GPU's time per frame without the per-command barriers (run --gpu-frame-timing) -------------------------------------------------------------------------------------
// Two timestamps around every command buffer the queue submits (stage: all commands, so each is written when everything before it in the queue has finished): the first when the
// buffer's own work starts to run, the second when it has all finished. The game makes one command buffer per frame (and the frame-rate enhancement's flip copy is a tiny one
// of its own), so a frame's busy time is the sum of its buffers' intervals and holds no idle time of the GPU waiting for the CPU. It adds no timestamp and no barrier around the
// commands inside: that is what the performance capture's per-command timing adds, and the reason its figure is larger. Off, it costs one relaxed load per command buffer.
void vk_gpu_frame_timing_enable(bool on);
std::vector<VkGpuFrameTime> vk_gpu_buffer_times();
void vk_gpu_frame_begin(VkQueueData& queue);  // a command buffer was just opened (the recording thread)
void vk_gpu_frame_end(VkQueueData& queue);    // the open command buffer is about to be ended
// vulkan_backend.gpu_frames: the distribution of the busy time and span of every frame (median, p95, p99, max) and the busy time of the first 16,384 frames in order.
void vk_gpu_frame_report(JsonWriter& json);

}  // namespace ttyd
