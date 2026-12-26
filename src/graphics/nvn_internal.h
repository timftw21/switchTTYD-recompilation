#pragma once
// The inside of the NVN front end: the function table, how a native NVN function is written and registered, and the helpers every
// nvn_*.cpp shares. Not included outside src/graphics.

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>

#include "common/bytes.h"
#include "cpu/context.h"
#include "cpu/stop.h"
#include "graphics/nvn.h"
#include "graphics/nvn_objects.h"
#include "system/native.h"

namespace ttyd {

// ---- the function table ------------------------------------------------------------------------------------------------------

inline constexpr u32 kNvnFunctionCount = 534;  // the console's names (nvn_names.cpp)

struct NvnFunctionName {
    const char* name;  // without the "nvn" prefix, as the driver's table holds it
    u32 driver;        // offset in the sdk module of the driver's function for it
};
extern const NvnFunctionName kNvnFunctionNames[kNvnFunctionCount];  // sorted: the driver finds a name by binary search

using NvnImpl = void (*)(Context&);

// Index of a name (without "nvn"), or -1.
int nvn_find(std::string_view name);
const char* nvn_name(u32 index);
// The guest address of the translated driver function behind a name (needs the table installed).
u64 nvn_driver_address(u32 index);
// Runs the driver's translated function for `index` with the registers as they are (a tail call, as call_original does).
void nvn_call_driver(Context& c, u32 index);
// The entry address for a guest C string such as "nvnDeviceInitialize", or 0 when the console's table has no such name.
u64 nvn_proc_address(const char* name);
// Calls the driver's translated function for a name with integer arguments and returns x0 (for reading builders the game filled in).
// The caller's x30 is kept, so a stop after the call still reports the real caller.
u64 nvn_driver_value(Context& c, std::string_view name, std::initializer_list<u64> args);
// The sdk module's guest base once the tables are installed (data the driver reads, such as its format table, is found from it).
u64 nvn_sdk_base();
// The same for a function of the driver that has no NVN name (a helper some entries share): `offset` is its place in the sdk module.
u64 nvn_driver_call(Context& c, u64 offset, std::initializer_list<u64> args);
// Compares `count` names and driver offsets (the layout of kNvnFunctionNames) with the loaded sdk image's own table: the strings at sdk
// 0xb34373 with their offsets at 0xb37cdc, and the function pointers at 0xd03428. Returns a sentence that names the first difference,
// or an empty string when the table is the driver's.
std::string nvn_table_difference(const NvnFunctionName* table, u32 count);

void nvn_install_entries();
// The queue calls' bodies (nvn_queue.cpp). The game's thread runs them at the call, or the recording thread (vk_recorder.h) for each item; each takes the submit lock itself. `epoch` is
// vk_sync_reset's (0: the sync is reset here); `crop` is the window's crop as it was at the present.
struct PresentNote;
void nvn_queue_submit_body(Context& c, NvnQueue& queue, u32 count, const u64* handles);
void nvn_queue_fence_body(NvnQueue& queue, NvnSync& sync, u64 epoch);
void nvn_queue_wait_body(Context& c, NvnQueue& queue, NvnSync& sync);
void nvn_queue_flush_body(NvnQueue& queue);
// The recording thread's flip copy: the copy of the finished texture into ring image `flip`, the readiness measure's arm for it (slot_start: nvn_window_present's) and the publication of the flip's
// frame to the window's flips.
void nvn_queue_flip_copy_body(Context& c, NvnQueue& queue, NvnWindow& window, u32 index, u32 flip, const u32* crop, u64 frame, std::chrono::steady_clock::time_point slot_start);
// The recording thread's present: the present itself and the retirement of the pools.
void nvn_queue_present_body(Context& c, NvnQueue& queue, NvnWindow& window, u32 index, u64 frame, const u32* crop, const PresentNote& note);
// The submit lock (nvn_queue.cpp): one submit at a time, the recording thread's and any inline call's.
std::mutex& nvn_submit_lock();
// The run report's nvn.sync_waits (nvn_queue.cpp): the nvnSyncWait calls that blocked, by sync.
void nvn_sync_wait_report(JsonWriter& json);
// Signals a sync (nvn_queue.cpp): its work is complete. The Vulkan back end calls it from a completion thread when the fence's timeline value is reached.
void nvn_sync_signal(NvnSyncState& state, u64 epoch = 0);
// Writes the GPU description the driver's translated sizing code reads into the game's device storage (nvn_texture.cpp).
void nvn_fill_gpu_record(u64 device_storage, u32 flags);
void nvn_gpu_record_report(JsonWriter& json);  // each field of it with its value and whether the binary establishes it or it is assumed
void nvn_device_report(JsonWriter& json);       // the device section of the report: the queries the game made and where each answer came from
u64 nvn_function_calls(u32 index);

struct NvnTableStats {
    u32 total = 0, native = 0, driver_original = 0, called = 0, called_implemented = 0;
};
NvnTableStats nvn_table_stats();
const NvnOptions& nvn_options();
void nvn_table_report(JsonWriter& json);
void nvn_objects_report(JsonWriter& json);

// Registration. NVN_FN(DeviceInitialize) { ... } defines the native function nvn_DeviceInitialize and registers it under the name
// "DeviceInitialize" before main. Each nvn_*.cpp has a link function (nvn_link_<file>) that nvn_start calls, so the static library
// keeps the file and its registrars.
struct NvnRegistrar {
    NvnRegistrar(const char* name, NvnImpl fn, FpDomain domain);
};
// The names the driver's own translated function serves (see nvn_proc_table.cpp): pure state that reads and writes only the object
// it is given. One registrar lists a family.
struct NvnDriverRegistrar {
    NvnDriverRegistrar(std::initializer_list<const char*> names);
};

// An entry that only copies bits can keep the guest's FP environment.
// Arithmetic and calls into the host graphics API need the host domain.
#define NVN_FN(name) NVN_ENTRY(name, Host)
#define NVN_BITS(name) NVN_ENTRY(name, Guest)
#define NVN_ENTRY(name, domain)                                            \
    static void nvn_##name(::ttyd::Context& c);                            \
    static const ::ttyd::NvnRegistrar nvn_registrar_##name(#name, &nvn_##name, ::ttyd::FpDomain::domain); \
    static void nvn_##name([[maybe_unused]] ::ttyd::Context& c)


// Commands (nvn_commands.cpp, nvn_command_defs.cpp).
NvnCommandBuffer* nvn_command_buffer_at(u64 storage);
u32 nvn_command_register(const char* name, const char* spec);  // the opcode of a command: the order they register in
const char* nvn_command_name(u32 opcode);
std::string_view nvn_command_name_view(u32 opcode);  // the same name, measured once at registration: what the per-command paths use
u32 nvn_command_count();                             // the commands registered: their opcodes are 0 to count - 1 (every one registers before main)
u32 nvn_command_find(std::string_view name);  // the opcode of a command by name, or kOpEnd when there is none
// A table indexed by opcode, made from the command names: `kind_of_name(name)` for each registered command, `unknown` for any other opcode (a name of "?"). The paths that run for every
// command (the walk, the Vulkan back end) make theirs once, in a static, instead of comparing the name with strings per command.
template <class T, class Classify>
std::vector<T> nvn_opcode_table(Classify&& kind_of_name) {
    std::vector<T> table(nvn_command_count());
    for (u32 opcode = 0; opcode < table.size(); ++opcode) table[opcode] = kind_of_name(nvn_command_name_view(opcode));
    return table;
}
void record_command(Context& c, u32 opcode, const char* spec, u64 metadata = 0, std::span<const std::byte> extra = {});
void nvn_commands_submit(Context& c, NvnQueue& queue, u64 handle);
u32 nvn_deepest_call();            // the deepest nesting of CallCommands a submit walked (1: a submitted recording called others, which called none)
u64 nvn_zeroed_counter_reports();  // reports of counters that count rendering that run --counters zero answered with 0
void nvn_zeroed_counter_report(JsonWriter& json);  // the same by counter type, as a JSON member
void nvn_command_execute(Context& c, NvnQueue& queue, u32 opcode, const u32* words, u32 count);
// The storage the first `levels` levels of a texture need by the block-linear rule (nvn_texture.cpp), for nvn_checks.cpp to compare with the driver's answer.
// Width, height and depth are always level 0's: a level's block shape is level 0's clamped to the level.
u64 nvn_block_linear_size(u32 target, u32 format, u32 width, u32 height, u32 depth, u32 levels = 1);
// The geometry of one level of a block-linear texture by the rule above (the same code the CPU texel access uses), for the Vulkan upload and its checks.
struct NvnBlockLinearLevel {
    u32 width_blocks = 0, height_blocks = 0, depth = 1;
    u64 gob_columns = 0, blocks_down = 0;
    u32 gobs_tall = 1, gobs_deep = 1;
    u64 storage_bytes = 0;
};
// Level `level` of a texture whose level 0 is width x height x depth. False: the format has no size in the driver's table. `shape`: NvnTexture::block_shape.
bool nvn_block_linear_level(u32 target, u32 format, u32 width, u32 height, u32 depth, u32 level, NvnBlockLinearLevel* out, u32 shape = 0);
// The byte offset of byte `x_bytes` of block row `y` in slice `z` of level `level` (from the level's start), for a texture whose level 0 is width x height x
// depth (the CPU reference the GPU deswizzle is checked against).
u64 nvn_block_linear_offset(u32 target, u32 format, u32 width, u32 height, u32 depth, u32 level, u64 x_bytes, u64 y, u64 z, u32 shape = 0);
// The driver's own 48-byte entry for a format (sdk GOT 0xd18b60; byte +8 and +9 the block's size in texels, +10 to +15 the bits of R, G, B, A, depth and
// stencil, +16 the bytes of a block, +18 set for sRGB, +19 set for normalized types), or null past the table.
const u8* nvn_format_entry(u32 format);
// A format's block in the driver's table: texels across and down, bytes (0 bytes: the table has no such format).
void nvn_format_block(u32 format, u32* block_width, u32* block_height, u32* bytes);
// The block shape of that rule as log2 of the GOBs a block is tall and slices deep, for a level `n` texel blocks high (2D) or `n` slices deep (3D).
void nvn_block_shape(bool three_d, u32 n, u32* tall_log2, u32* deep_log2);
void nvn_link_device();
void nvn_link_memory();
void nvn_link_texture();
void nvn_link_commands();
void nvn_link_queue();
void nvn_link_window();
void nvn_link_program();
void nvn_link_state();
void nvn_link_command_defs();

// Stops the run: this NVN function needs something the headless back end cannot do until step 4 (rendering), or an input it has no
// behaviour for. Reports the function, the reason and the caller. Call it as nvn_unsupported(c, __func__, "reason").
[[noreturn]] void nvn_unsupported(Context& c, const char* function, const char* reason);

}  // namespace ttyd
