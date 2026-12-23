#pragma once
// Diagnosis of a GPU that stops answering (DESIGN.txt section 4, step 4 M4): which command was it?
//
// A device loss (VK_ERROR_DEVICE_LOST) on the NVIDIA driver is a hung or faulting shader, and on Windows the driver resets itself and the process learns it from the next wait. Three
// pieces turn it from "the device was lost at present 249" into a command and a shader:
//
//  - Every draw and dispatch the back end records is noted in a ring of the last 4096 (its kind, the stages' hashes, the counts and the present it belongs to) and, when the device offers
//    VK_NV_device_diagnostic_checkpoints, preceded by a checkpoint whose marker is the note's number: after a loss the driver says which marker each pipeline stage reached last. The clears,
//    copies and uploads between them are noted too, with the marker behind them.
//  - VK_EXT_device_fault, when the device offers it, adds the fault's description and the addresses it names.
//  - The guard of the shader (nvn.h, shader_guard): stages translated with a block budget that set a flag when an invocation spends it. The flag is a word of a host-visible buffer
//    whose address the push constants carry (word 8 and 9); vk_diag_guard_check, called after every submit completes, stops the run naming the stage.
//
// All of it is for stopping the run with a name; none of it changes what the GPU computes.

#include <functional>
#include <string>
#include <string_view>

#include "graphics/vk_device.h"

namespace ttyd {

struct ShaderRow;

struct VkDiagCommand {
    const char* kind = "";                    // a static string: "draw", "draw indexed", "dispatch", ...
    const ShaderRow* stages[3] = {};          // the stages the command ran (vertex, fragment, geometry or tessellation; a dispatch's compute stage is the first)
    u32 a = 0, b = 0, c = 0, d = 0;           // the counts: vertices or indices, instances, base vertex, topology; the group counts of a dispatch (a, b, c)
    u32 queue = 0;
    // The buffers the stage reads through the driver's banks, as the command bound them (up to four storage buffers by slot, up to three uniform buffers by bank): what a fault's
    // address can be traced to after the process is gone (crash forensics file).
    // (No member initializers in Bound and Texture: a command is made on the hot path, and the arrays of them are never read past their counts, so they are not zeroed.)
    struct Bound {
        u32 index;
        u64 address, size;
        u64 shown;  // the host address of the words the draw binds instead of the buffer's own memory (the frame-rate enhancement's blended copy, vk_interpolate.h), or 0
    };
    Bound storage[4], uniform[3];
    u32 storage_count = 0, uniform_count = 0;
    // For the report of a command the GPU did not finish (the breadcrumbs name it): the textures its stages bind at the slots they read, and the pixel stage's uniform buffers
    // (`uniform` holds the first stage's). A hung pixel stage's loop can take its bound from a texture's size (the hang of 2026-11-29: change_layer's ray march).
    struct Texture {
        u8 stage, slot, levels, base_level;  // NVN stage (0 vertex, 1 pixel, 4 tessellation evaluation, 5 compute) and the handle slot (bank 2 byte 0x20 + 8 slot)
        u32 id, format, width, height, depth;
    };
    Texture textures[16];
    u32 texture_count = 0;
    Bound stage_uniform[2][8];  // every uniform buffer the first stage [0] (vertex or compute) and the pixel stage [1] read, written in full to gpu-hang.txt at a hang
    u32 stage_uniform_count[2] = {};
    // and their storage buffers (c0 slots): a bindless stage can load its texture handles from one (change_layer's pixel stage, LDG at 0x1288)
    Bound stage_storage[2][4];
    u32 stage_storage_count[2] = {};
};

// Notes a command about to be recorded into `cb`, or a transfer just recorded (in the ring of notes, in the crash forensics file, and as the GPU breadcrumbs), and sets the driver's checkpoint when the run asked
// for checkpoints (run --nv-diagnostics or --gpu-sync: a driver call per command); returns its number (1 on).
u64 vk_diag_mark(VkCommandBuffer cb, const VkDiagCommand& command);
// The same without the copy of a command that is about to be thrown away: begin returns the note's own place in the ring (its numbers and counts are reset, nothing else is: fill it,
// then end), end does what vk_diag_mark does after the copy. Nothing may be noted between the two (the draw's path notes nothing else).
VkDiagCommand& vk_diag_note_begin(u32 queue);
u64 vk_diag_note_end(VkCommandBuffer cb, VkDiagCommand& command);
// A command's record in the crash forensics file in its compact form (what the hot path writes: the text of a record cost 400 ns to make), and its text.
#pragma pack(push, 1)
struct VkDiagCrashRecord {
    static constexpr u8 kTag = 1;  // the first byte of a compact record (a text record starts with '#')
    u8 tag = kTag, storage_count = 0, uniform_count = 0, pad = 0;
    u32 queue = 0, a = 0, b = 0, c = 0, d = 0;
    u64 present = 0;
    char kind[32] = {};
    char hash[3][13] = {};  // the first 12 characters of each stage's hash (the whole hash when shorter), "-" for none
    struct Bound {
        u32 index;
        u64 address, size;
    } storage[4], uniform[3];
};
#pragma pack(pop)
static_assert(sizeof(VkDiagCrashRecord) <= 248);
size_t vk_diag_format_crash_record(char* out, size_t size, u64 seq, const VkDiagCrashRecord& record);
VkDiagCrashRecord vk_diag_crash_record_of(const VkDiagCommand& command, u64 present);
// The text of a command's record in the crash forensics file (`#12 present=3 queue=0 kind=draw vertex=... storage=3:0x...+0x...`, what ttyd-tool crash-report prints), made without snprintf (which
// allocates) into `out` of `size` bytes, cut at the end like snprintf's. Returns its length. vk_diag_selftest compares it with the snprintf version it replaced.
size_t vk_diag_format_record(char* out, size_t size, u64 seq, u64 present, const VkDiagCommand& command);
void vk_diag_selftest(const std::function<void(std::string_view, bool)>& check);
// The present the back end is on, for the notes (called at each present).
void vk_diag_present(u64 present);
u64 vk_diag_present_now();  // the present the back end is on (for notes made outside the recording path)
// After a VK_ERROR_DEVICE_LOST: the text that names the last checkpoints the driver reached, the commands around them and the device fault report. Empty when nothing was noted.
std::string vk_diag_device_lost_report();
// The first thing done on a device loss, before anything else touches the device: builds that report and writes it to the crash forensics file (diagnostics/crash_ring.h) and to stderr.
// Returns the report (for the stop's text). Safe to call again.
std::string vk_diag_note_device_lost(const char* where);
// The number of commands noted so far (the exception handler's "last command noted").
u64 vk_diag_commands_noted();

// The stall gate. When a queue has submitted work and its timeline has not moved for kVkDiagStallMs, its completion thread sets the gate, and the next command that is recorded
// waits (up to 10 s) until the GPU moves again. A hung GPU is reset by the operating system after 2 s; the completion thread's next read then returns VK_ERROR_DEVICE_LOST and
// writes the device-lost report. Without the gate the recording thread went on calling the driver during the reset, and the driver crashed there first (M5b, presents 989 and 992).
inline constexpr u64 kVkDiagStallMs = 750;
void vk_diag_set_stalled(bool stalled);
// The completion thread has just set the gate: the breadcrumbs and gpu-hang.txt are written now, from host memory and with no driver call, while the GPU is still hung and
// before the reset. (They were written only when the recording thread reached its next command; when it was itself waiting on the GPU, the loss came first and nothing was.)
void vk_diag_stall_seen(u32 queue, u64 completed, u64 submitted, u64 since_progress_ms);

// The run report's "diagnostics" object: what is on (checkpoints, device fault, robust images, the guard), the commands noted and the last 24 of them.
void vk_diag_report(JsonWriter& json);

// The command number `seq` as text: its kind, present, stages and counts; with `buffers`, the buffers it bound (pool id, offset) and the textures vk_diag_detail kept for it.
std::string vk_diag_describe_command(u64 seq, bool buffers = false);
// What a command binds beyond the note's buffers (its textures and images), kept for the last 64 commands when --gpu-sync is on (the report of a command that did not finish).
void vk_diag_detail(u64 seq, std::string text);

// run --gpu-sync submit|command (nvn.h): the recording thread waits for the GPU after every submit, or after every draw and dispatch, with a limit of gpu_sync_timeout_ms. A command
// that is not finished in time stops the run, from the recording thread and BEFORE the operating system resets the GPU (2 s), with the report below: the command, the commands since
// the last wait, the buffers and textures they bound, and what the checkpoint extension says the driver reached. The deterministic version of the stall gate: it needs neither the
// driver's answer to VK_EXT_device_fault nor a device loss to name the command.
void vk_diag_gpu_sync_start(const NvnOptions& options);
bool vk_diag_gpu_sync_on();        // a mode is on and the present it starts at has been reached
bool vk_diag_gpu_sync_commands();  // command mode, and the present has been reached: each draw and dispatch ends its command buffer
bool vk_diag_gpu_sync_before_dispatch();  // command or before-dispatch mode: the command buffer ends (and is waited for) before each dispatch
bool vk_diag_gpu_sync_after_dispatch();   // after-dispatch mode: and after each dispatch
u32 vk_diag_gpu_sync_timeout_ms();
void vk_diag_gpu_sync_done();      // a wait ended in time: the commands up to the last one noted are known to have run
[[noreturn]] void vk_diag_gpu_sync_timeout(u32 queue, u64 value, u64 reached, const char* where);
bool vk_diag_gpu_hung();           // the sync report was made, or a device loss or an endless wait was noted: the GPU is not waited for any more (vk_drain returns at once)
void vk_diag_gpu_sync_note_wait(u64 microseconds);

// run --trace-commands (nvn.h): while the present is in the traced range, vk_diag_trace_on() is true; vk_diag_trace(seq) writes the command (after its detail was kept: vk_diag_detail) to
// data/local/reports/command-trace.txt when its stages match --trace-stage: stages, counts, bound buffers with their pools, the textures, and the first bytes of each buffer it reads.
bool vk_diag_trace_on();
void vk_diag_trace(u64 seq);  // a wait that ended in time took this long (the report's slowest wait)

// The shader guard. vk_diag_guard_start allocates the host-visible flag buffer (4 words: a trip count, the tag of the last stage that tripped, its block and the lowest
// invocation's thread); vk_diag_guard_address is what the push constants carry (0 when the guard is off); vk_diag_guard_check stops the run when a stage has tripped.
void vk_diag_guard_start(u32 budget);
u64 vk_diag_guard_address();
u32 vk_diag_guard_budget();
void vk_diag_guard_check(const char* where);
// The memory pools the global memory guard allows an access to be in (a stage built with the guard checks its LDG and STG addresses against them): added when a pool is created, removed
// when its memory is freed (after the last command that uses it).
void vk_diag_pool_added(u64 base, u64 size);
void vk_diag_pool_removed(u64 base);

}  // namespace ttyd
