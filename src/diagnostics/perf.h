#pragma once
// The performance capture (DESIGN.txt sections 7 and 8): F10 in ttyd, `ttyd-tool run --perf-capture <present>[:<frames>]` in a headless run.
//
// Over a window of presents (150 by default: 5 s of play at 30 fps) it records:
//  - frames: the time between presents; each registered thread's CPU time (its cycle counter); the time each thread spent in each zone; the renderer's counters (draws, uploads,
//    images, pools, ...), the counters below and memory; and the GPU time of the frame's commands (vk_gpu_timing.h: timestamps around every draw, dispatch, clear and copy);
//  - zones: named spans of the runtime's own work (command translation, draw recording, texture uploads, shader waits, kernel waits, the frame pacing wait, file reads, ...), timed
//    on the thread that runs them. A zone costs one relaxed load when no capture runs;
//  - samples: a sampling profiler at 1 kHz. A registered thread that is not in a waiting zone is suspended for a few microseconds, its registers and the top of its stack are copied,
//    and it is resumed; the copy is unwound afterwards with the executable's unwind tables. A frame in generated code is a guest function (main_00123450, or the SDK's symbol), a
//    frame of the runtime is named through DbgHelp and the PDB beside the executable, any other frame by its module.
// After the window an analysis thread writes data/local/debug/perf-<date>-<time>-p<present>/:
//   summary.txt    the verdict (which thread or the GPU limits the frame, the headroom, the hitches) and the largest costs, ranked
//   perf.json      everything: per-frame records, threads, zones, systems, functions, stacks, GPU programs, hitches
//   stacks.folded  one line per distinct stack ("thread;zone;outermost;...;innermost count"), the flame graph format
// Nothing here runs on the game's threads beyond the zones and the per-present record; the capture's own cost is reported (the sampler's suspensions).

#include <atomic>
#include <functional>
#include <string>
#include <string_view>

#include "common/bytes.h"
#include "common/file.h"
#include "common/json.h"

namespace ttyd {

enum class PerfZone : u8 {
    None = 0,
    Svc,               // a supervisor call, outside the part of it that blocks
    KernelBlocked,     // a guest thread blocked in the kernel layer (a lock, a condition variable, WaitSynchronization, an address wait)
    KernelSleep,       // svcSleepThread
    NvnSubmit,         // nvnQueueSubmitCommands: the walk of the recorded commands and their translation to Vulkan
    VkDraw,            // the recording of one draw
    VkDispatch,        // the recording of one dispatch
    VkTransfer,        // clears, copies, fills and buffer updates
    VkDescriptors,     // the texture, image and sampler descriptors and the per-stage sets of a draw or dispatch
    VkTexturePrepare,  // making a texture's image current (uploads, deswizzles, ASTC decodes, layout changes)
    VkShaderWait,      // a draw waiting for its shader object (a compile or a binary-cache load)
    VkQueueSubmit,     // ending a command buffer and vkQueueSubmit2
    NvnPresent,        // nvnQueuePresentTexture
    NvnAcquireWait,    // nvnWindowAcquireTexture waiting for a free window texture: the frame pacing (60 Hz virtual vblank) wait
    NvnSyncWait,       // nvnSyncWait: the CPU waiting for the GPU
    NvnQueueFinish,    // nvnQueueFinish: the CPU waiting for everything submitted
    NvnPoolCreate,     // nvnMemoryPoolInitialize (importing the memory, the copy into device memory)
    FsOpen,            // nn::fs::OpenFile
    FsRead,            // nn::fs::ReadFile
    Movie,             // the movie player's decoding (FFmpeg)
    AudioMix,          // the audio device sink: handing a quantum to the output
    DisplayPass,       // ttyd's display thread: one pass (overlay, blit, submit)
    DisplayWait,       // the display thread waiting for a frame or an event
    DisplayAcquire,    // the display thread waiting for a swap chain image
    DisplayPresent,    // vkQueuePresentKHR (it may wait for the monitor's vertical blank)
    CompletionWait,    // a queue's completion thread waiting for the GPU
    CompletionAction,  // a completion thread running what a finished command buffer owed (syncs, reports, deferred destroys, read-backs)
    ShaderCompile,     // a shader worker making a shader object
    CaptureWork,       // the captures' own work (read-backs, PNG encoding, analysis): left out of the verdict
    RecorderIdle,      // the recording thread (vk_recorder.h) waiting for an item
    RecorderWait,      // a game thread waiting for the recording thread: the pass before at a present, a drain before an update pass or at an NVN entry point, a place in the FIFO, a movie's item
    VkRingWait,        // the recording thread (or the game's) waiting for the GPU to finish the command buffer a ring slot held, to record into it (vk_queue_cb)
    Count
};
inline constexpr u32 kPerfZones = static_cast<u32>(PerfZone::Count);
const char* perf_zone_name(PerfZone zone);    // "graphics: draw recording", ...
const char* perf_zone_key(PerfZone zone);     // "vk_draw", ... (the JSON key)
bool perf_zone_waits(PerfZone zone);          // a zone in which the thread waits rather than computes (no stack is sampled there)

// Counters that are always on (one relaxed add each), snapshotted per frame by the capture.
enum class PerfCounter : u8 { FsOpens, FsReads, FsReadBytes, ShaderObjectsQueued, ShaderObjectsMade, ShaderWaits, PoolsCreated, PoolBytes, TexturesCreated, Count };
inline constexpr u32 kPerfCounters = static_cast<u32>(PerfCounter::Count);
void perf_count(PerfCounter counter, u64 amount = 1);

// Every thread that runs the runtime's code registers itself when it starts (an allocation and a duplicated handle, once), so that the sampler can see it; a guest thread passes its
// kernel id. A thread that enters a zone without having registered is registered then, unnamed. `sampled` false keeps the sampler off it (the sampler's and the writers' own threads).
void perf_thread_register(const std::string& name, u64 guest_thread_id = 0, bool sampled = true);
void perf_thread_exiting();  // the thread is about to end (its record stays for the report)

extern std::atomic<bool> g_perf_zones_on;

// A zone for the rest of the scope: PerfScope zone(PerfZone::VkDraw);
class PerfScope {
public:
    explicit PerfScope(PerfZone zone) {
        if (g_perf_zones_on.load(std::memory_order_relaxed)) entered_ = enter(zone);
    }
    ~PerfScope() {
        if (entered_) leave();
    }
    PerfScope(const PerfScope&) = delete;
    PerfScope& operator=(const PerfScope&) = delete;

private:
    static bool enter(PerfZone zone);
    static void leave();
    bool entered_ = false;
};

// ---- the capture ----------------------------------------------------------------------------------------------------------------------------

struct PerfRequest {
    fs::path root;            // data/local/debug: the bundle goes into a new folder there
    u32 frames = 150;         // presents in the window (1 to 3600)
    u64 start_present = 0;    // 0: the next present; otherwise the first present the window starts at (run --perf-capture)
    std::string trigger;      // "F10", "run --perf-capture", "script"
    std::string context;      // what the player's side knows (the window, the display, the settings), as text lines for the report
    bool complete_updates = false;
    bool profile = true;       // sample stacks and time individual commands. Throughput runs time whole GPU buffers instead.
};
// Asks for a capture (any thread). While one is recording, a second request ends it early (F10 again). False with the reason when one is still being written.
bool perf_request(const PerfRequest& request, std::string& why);
// The window's present interval, noted by the graphics layer at every present before perf_present: the game's cadence is that many virtual vblanks, 60 Hz each, or H Hz each with the
// frame-rate enhancement (`display_hz`, frame_rate.h: every present is at interval 1, one flip per slot of the H Hz clock; the game updates 30 times a second among them). The verdict
// compares the frame interval with it, nvn_window.cpp has the vblank.
void perf_note_present_interval(u32 interval, double display_hz = 60.0, bool enhanced = false);
// The cadence the verdict holds the frame interval to, in ms: the window's present interval times the virtual vblank, 1/`display_hz` s (in real time: a --time-scale run has its vblanks closer). With
// no interval known (0) the nearest multiple of the vblank to the median interval, the old guess. `perf_below_cadence`: the median interval is over the cadence by more than 5 %.
double perf_cadence_ms(u32 present_interval, double median_interval_ms, u32 time_scale_milli, double display_hz = 60.0);
bool perf_below_cadence(double median_interval_ms, double cadence_ms);
void perf_selftest(const std::function<void(std::string_view, bool)>& check);
// With the recording thread: the game's thread at each of its presents, before it queues the present. What the game's threads have done so far is kept for perf_present, which runs on the recording
// thread once the game is already in its next pass. One relaxed load when no capture runs.
void perf_game_present(u64 frame);
// Called by the graphics layer at every present (the presenting thread, under the submit lock): starts, records and ends the window.
void perf_present(u64 frame);
// For the window's toast: "" when idle, else "recording 3.1 s", "analysing", "saved <dir>" (the last for 8 s), "failed: <why>".
std::string perf_status();
bool perf_busy();             // recording or analysing
// The run is ending: ends a recording window (written as far as it got) and waits up to `seconds` for the analysis to finish.
void perf_finish(double seconds);
bool perf_report(JsonWriter& json);  // the run report's "perf_capture" object: the bundles written

// The guest thread name the SDK keeps (nn::os ThreadType), or "" (system/boot.cpp reads it the same way for the hang report).
std::string perf_guest_thread_name(u64 guest_thread_id);

// A folder name for a capture bundle: <prefix>-YYYYMMDD-HHMMSS-p<present> (local time), and the local time as "YYYY-MM-DD HH:MM:SS".
std::string capture_folder_name(const char* prefix, u64 present);
std::string local_time_text();

}  // namespace ttyd
