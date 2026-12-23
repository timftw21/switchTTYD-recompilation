#pragma once
// What the native bindings keep, for the run report and for step 5's input and settings (DESIGN.txt sections 3 and 11).
// Each family has its own state in its own bind_<family>.cpp; this header names the few entry points other code uses.

#include <chrono>
#include <vector>

#include "common/json.h"
#include "cpu/context.h"
#include "system/platform_config.h"

namespace ttyd {

// nn::oe (bind_oe.cpp): the applet messages. The console sends them when the user or the system changes something; the
// values are AM's AppletMessage numbers (the game's message loop, main 0x3299b0, handles 4 to 31).
enum class OeMessage : u32 { None = 0, ExitRequest = 4, FocusStateChanged = 15, Resume = 16, OperationModeChanged = 30, PerformanceModeChanged = 31 };
void oe_post_message(OeMessage message);  // queues it and wakes a thread waiting in nn::oe::PopNotificationMessage
void oe_set_operation_mode(bool docked);  // run --operation-mode-at: nn::oe reports this mode from now on (the controller and audio device stay as they were) and posts OperationModeChanged (30)
bool oe_exit_allowed();  // whether the game would let the console close it now: false while it writes a save (any thread may ask)

// nn::hid (bind_hid.cpp): what the one connected controller does. All zero is "nothing pressed, sticks centred" (the run's state).
// buttons are nn::hid::NpadButton bits (A 0, B 1, X 2, Y 3, StickL 4, StickR 5, L 6, R 7, ZL 8, ZR 9, Plus 10, Minus 11, Left 12, Up 13,
// Right 14, Down 15: the game's own mapping, main 0x311b8c); sticks are s32 in -32767..32767.
struct NpadValues {
    u64 buttons = 0;
    s32 stick_l[2] = {0, 0};
    s32 stick_r[2] = {0, 0};
};
void hid_set_npad_values(const NpadValues& values);

struct NpadRumble {
    struct Motors {
        u16 low = 0, high = 0;
        bool operator==(const Motors&) const = default;
    };
    Motors hd, standard;  // the same effect for Switch actuators and conventional motors
    bool operator==(const NpadRumble&) const = default;
};
// The strength to give a pad now, including pulses since the last host poll. For conventional motors it changes at most every 10 ms, and every 50 ms unless the rumble gets clearly stronger.
NpadRumble hid_take_rumble(std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now());

// nv:: (bind_nv.cpp): the allocator and the memory the game gave the graphics driver (recorded, never used: NVN is native).
struct GraphicsAllocation {
    bool allocator_set = false;
    u64 allocate = 0, release = 0, reallocate = 0, user_data = 0;  // guest function pointers and the user data
    bool initialized = false;
    u64 memory = 0, memory_size = 0;  // the transfer memory given to nv::InitializeGraphics
};
const GraphicsAllocation& graphics_allocation();

// nn::vi (bind_vi.cpp): the display the game opened, its layer and the native window handle NVN builds its window on.
struct ViState {
    bool initialized = false;
    u64 display = 0, layer = 0, native_window = 0;  // the opaque handles the game holds (0: not yet)
    u32 width = 0, height = 0;                       // the display's size: 1920x1080 docked, 1280x720 handheld
};
const ViState& vi_state();

// nn::audio (bind_audio.cpp): the SDK's own audio renderer runs in-process (translated) and these bindings drive it, give it its platform
// layer (the DSP stubs, the audio devices) and serve AudioOut. Everything is muted: the mixed output is measured (and written as a WAV
// with --capture full), never played.
struct AudioOptions {
    bool capture_full = false;
    fs::path capture_dir;  // audio.wav goes here with capture_full
};
void audio_start(const AudioOptions& options);  // once, before the guest starts: finds the SDK functions the bindings call, sizes the buffers
// What the renderer produced since the run began (the self-test and the report read it).
struct AudioStats {
    u64 systems_started = 0;     // renderers that joined the loop (a restarted one counts again)
    u64 systems_registered = 0;  // renderers in the loop now
    u64 quanta = 0;           // command lists the DSP stand-in processed
    u64 late_quanta = 0;      // quanta whose deadline had passed before the thread asked for the next one
    u64 output_frames = 0;    // frames the device sinks received
    u64 output_hash = 0;      // FNV-1a over the 16-bit samples, in order
    u32 peak_voices = 0;      // the most voices playing in one quantum
    u32 peak_sample = 0;      // the largest 16-bit magnitude
    u32 channels = 0, rate = 0;
    u64 audio_out_frames = 0, audio_out_released = 0;  // AudioOut: frames played, buffers released
};
AudioStats audio_stats();
struct AudioOutPosition {
    u64 id = 0, played_frames = 0;
    u32 rate = 0;
    bool started = false, queued = false;
};
AudioOutPosition audio_out_position(u64 address);
// The play path: where the renderer's mixed output goes. The renderer or standalone AudioOut clock delivers serialized interleaved
// 16-bit frames, and must not block, allocate or lock (the audio ring's push is all it does). Set before the guest starts; null (the default) plays nothing.
using AudioOutputFunction = void (*)(void* user, const s16* frames, u32 frame_count, u32 channels, u32 rate);
void audio_set_output(AudioOutputFunction function, void* user);
// The interleaved 16-bit frames of the last quantum's first device sink (for the self-test).
std::vector<s16> audio_last_output();
// The self-test keeps every frame the first device sink gets, in order (off by default: a run would keep them for ever).
void audio_collect_output(bool on);
std::vector<s16> audio_collected_output();
// The report sections, one per family; platform_report writes all of them under "platform".
void audio_report(JsonWriter& json);
void movie_report(JsonWriter& json);
void oe_report(JsonWriter& json);
void time_report(JsonWriter& json);
void csrng_report(JsonWriter& json);
void hid_report(JsonWriter& json);
void fs_report(JsonWriter& json);
void account_report(JsonWriter& json);
void nv_report(JsonWriter& json);
void vi_report(JsonWriter& json);
void platform_report(JsonWriter& json);

// Called once before the guest starts (run --headless): opens what the fs binding serves (the RomFS index, the save directory).
void fs_start(const PlatformConfig& config);
// Replace the committed save and retire this session's working copy just before restarting.
void fs_import_switch_save(const class SwitchSave& incoming);
// Loads the host time zone data (bind_time.cpp), likewise.
void time_start();

}  // namespace ttyd
